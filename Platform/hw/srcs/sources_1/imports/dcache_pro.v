`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
    input [31:0]cpu_data_i,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output reg [31:0]cpu_data_o,
    output dcache_rdy_o,
	output reg dcache_data_vld_o,
	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input clean_all_i,       // fence.i: write back every dirty line (level, held until clean_done_o)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished
	// v3 Opt H, cbo range: the same walk over the sets of the lines [range_lo_i, range_hi_i)
	// (at most 512 sets, starting at range_lo_i's set). Level, held until clean_done_o.
	input range_i,
	input [26:0] range_lo_i,  // line address (byte address / 32) of the first line
	input [27:0] range_hi_i,  // one past the last line
	input range_wb_i,         // write back the dirty lines in the range
	input range_inv_i,        // invalidate the lines in the range (after the write back)
	
	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	reg data_vld;
	
	// way parameter //
	wire [17:0] tag_0,tag_1;
    reg [1:0]cpu_wr;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty;
	reg vld_i;
	reg dty_i;
	wire dty_0,dty_1;
    reg [17:0]cache_tag_i;
    reg [8:0]cache_idx_i;
    reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [17:0]tag_i;
    wire [8:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [31:0]cpu_data_o1,cpu_data_o0;
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_rd;
	reg hold_cpu_wr;
    reg [17:0]hold_tag_i;
    reg [8:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_wb;
	reg hold_flush;
	reg hold_inv;
	reg [17:0]hold_tag0;
	reg [17:0]hold_tag1;
	reg hold_vld0, hold_vld1;
	reg hold_dty0, hold_dty1;
	reg hold_lru;
	
	// decode address
	assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];
	
    // replacement related parameter  //
    wire lru;
	reg do_lru;

    // hit_miss & replacement policy //
    // v3 Opt J: tag/valid/dirty/lru are registered in IDLE->LOOKUP so the
    // 512-entry LUTRAM read is decoupled from tag compare, BRAM cpu_wr, and
    // lru/dty/vld write enables.
    reg data_o_sel;
	wire vld_0,vld_1;
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire lk_match1 = hold_vld1 & (hold_tag_i == hold_tag1);
    wire lk_match0 = hold_vld0 & (hold_tag_i == hold_tag0);
    wire lk_comp   = hold_cpu_rd | hold_cpu_wr;
    wire lk_hit    = lk_comp & (lk_match0 | lk_match1);
    wire lk_is_dty = hold_lru ? hold_dty1 : hold_dty0;
    assign hit_o   = (cs == LOOKUP) & lk_hit;
	
    
    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: compare latched tag/valid/dirty at walk_idx
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: all 512 sets clean (cbo range: all its sets done)
	parameter LOOKUP = 11;      // v3 Opt J: compare latched tag/valid/dirty/lru
	parameter CL_RD = 12;       // v3 Opt J: read tag/valid/dirty at walk_idx before CL_SCAN

    reg [3:0]cs, ns;

	// fence.i whole-cache writeback walk state (also the cbo range walk, v3 Opt H)
	reg [8:0]walk_idx;
	reg [8:0]walk_cnt;   // sets done
	reg [8:0]walk_last;  // sets to do - 1
	reg walk_way;
	reg [17:0]walk_tag;
	reg [17:0]walk_tag0_r, walk_tag1_r;
	reg walk_vld0_r, walk_vld1_r;
	reg walk_dty0_r, walk_dty1_r;
	// cbo range: lines of the walked set inside [range_lo_i, range_hi_i); fence.i: every line
	wire [27:0] walk_line0 = {1'b0, walk_tag0_r, walk_idx};
	wire [27:0] walk_line1 = {1'b0, walk_tag1_r, walk_idx};
	wire walk_in0 = walk_vld0_r & (~range_i | ((walk_line0 >= {1'b0, range_lo_i}) & (walk_line0 < range_hi_i)));
	wire walk_in1 = walk_vld1_r & (~range_i | ((walk_line1 >= {1'b0, range_lo_i}) & (walk_line1 < range_hi_i)));
	wire walk_wb_en = ~range_i | range_wb_i;
	wire walk_dty0 = walk_in0 & walk_dty0_r & walk_wb_en;
	wire walk_dty1 = walk_in1 & walk_dty1_r & walk_wb_en;
	wire walk_inv = range_i & range_inv_i;
	wire [27:0] range_len = range_hi_i - {1'b0, range_lo_i};
	wire range_empty = (range_hi_i <= {1'b0, range_lo_i});
	assign clean_done_o = (cs == CL_DONE);

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_idx <= 0;
			walk_cnt <= 0;
			walk_last <= 0;
			walk_way <= 0;
			walk_tag <= 0;
			walk_tag0_r <= 0;
			walk_tag1_r <= 0;
			walk_vld0_r <= 0;
			walk_vld1_r <= 0;
			walk_dty0_r <= 0;
			walk_dty1_r <= 0;
		end
		else if(cs == IDLE)begin
			walk_idx <= range_i ? range_lo_i[8:0] : 9'd0;
			walk_cnt <= 0;
			walk_last <= (range_i & (range_len[27:9] == 0)) ? range_len[8:0] - 9'd1 : 9'd511;
		end
		else if(cs == CL_RD)begin
			walk_tag0_r <= tag_0;
			walk_tag1_r <= tag_1;
			walk_vld0_r <= vld_0;
			walk_vld1_r <= vld_1;
			walk_dty0_r <= dty_0;
			walk_dty1_r <= dty_1;
		end
		else if(cs == CL_SCAN)begin
			if(walk_dty0 | walk_dty1)begin
				walk_way <= ~walk_dty0;
				walk_tag <= walk_dty0 ? walk_tag0_r : walk_tag1_r;
			end
			else begin
				walk_idx <= walk_idx + 1;
				walk_cnt <= walk_cnt + 1;
			end
		end
	end
    //reg skip_wb;
	
	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_tag0        <= 0;
			hold_tag1        <= 0;
			hold_vld0        <= 0;
			hold_vld1        <= 0;
			hold_dty0        <= 0;
			hold_dty1        <= 0;
			hold_lru         <= 0;
			hold_cpu_rd      <= 0;
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_idx_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_inv         <= 0;
			hold_mask        <= 0;
			hold_match0      <= 0;
            hold_match1      <= 0;end
		else if(cs == IDLE)begin 
			hold_tag0        <= tag_0;
			hold_tag1        <= tag_1;
			hold_vld0        <= vld_0;
			hold_vld1        <= vld_1;
			hold_dty0        <= dty_0;
			hold_dty1        <= dty_1;
			hold_lru         <= lru;
			hold_cpu_rd      <= cpu_req_rd;
			hold_cpu_wr      <= cpu_req_wr;
            hold_tag_i       <= tag_i;
            hold_idx_i       <= idx_i;
            hold_word_ofs    <= word_ofs_i;
            hold_data_i      <= cpu_data_i;
			hold_flush       <= flush_i;
            hold_wb          <= writeback_i;
            hold_inv         <= invalidate_i;
            hold_mask        <= mask_i;
		end
		else if(cs == LOOKUP)begin
            hold_match0      <= lk_match0;
            hold_match1      <= lk_match1;
		end
    end
    
    // state control //
    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n)
            cs <= IDLE;
        else
            cs <= ns;
    end
    
	// state transfer //
    always@(*)begin
        ns = IDLE;
		case(cs)
			IDLE :  if(clean_all_i | range_i)
						ns = (range_i & range_empty) ? CL_DONE : CL_RD;
					else if(comp_mode | flush_i | writeback_i | invalidate_i)
						ns = LOOKUP;
					else
						ns = IDLE;
			LOOKUP: if(hold_flush | hold_wb)
						ns = (lk_match1 & hold_dty1 | lk_match0 & hold_dty0) ? WM : IDLE;
					else if(hold_inv | lk_hit | !lk_comp)
						ns = IDLE;
					else if(lk_is_dty)
						ns = WM;
					else
						ns = RM;
			WM : 	if(wm_rdy)
						ns = WMEND;
					else
						ns = WM;
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						ns = (hold_wb | hold_flush) ? IDLE : RM;
					end
				    else if(wm_complete & ~wm_success)
				        ns = IDLE;
					else
						ns = WMEND;
			RM : 	if(rm_rdy)
						ns = RMEND;
					else
						ns = RM;
			RMEND : if(rm_complete)begin
						ns = rm_success ? RECOMP : IDLE;
					end
					else 
						ns = RMEND;
			RECOMP: begin
			            ns = IDLE;
			        end               
			CL_RD:  ns = CL_SCAN;
			CL_SCAN:if(walk_dty0 | walk_dty1)
						ns = CL_WM;
					else if(walk_cnt == walk_last)
						ns = CL_DONE;
					else
						ns = CL_RD;
			CL_WM : if(wm_rdy)
						ns = CL_WMEND;
					else
						ns = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns = CL_RD;
					else
						ns = CL_WMEND;
			CL_DONE: ns = IDLE;
			default:ns = IDLE;
		endcase
	end

    always@(*)begin
		data_vld = 0;
        do_lru = 0;
        vld_i = 0;
        wr_vld = 2'b00;
        cpu_wr = 2'b00;
        dty_i = 0;
        wr_dty = 2'b00;
        mem_wr = 2'b00;
        {exception_saf,exception_laf} = 0;
		case(cs)
			LOOKUP: if(hold_flush | hold_wb)begin
						wr_vld = hold_flush ? {lk_match1 & ~hold_dty1, lk_match0 & ~hold_dty0} : 2'b00;
						data_vld = (ns == IDLE);
					end
					else if(hold_inv) begin
                        wr_vld = {lk_match1, lk_match0};
						wr_dty = {lk_match1, lk_match0};
						data_vld = 1;
					end
					else if(lk_hit)begin
						do_lru = 1;
						cpu_wr = {hold_cpu_wr & lk_match1, hold_cpu_wr & lk_match0};
						dty_i = hold_cpu_wr;
						wr_dty = cpu_wr;
						data_vld = 1;
					end
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {hold_lru, ~hold_lru};
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						data_vld = ns == IDLE;
					end
				    else if(wm_complete & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr = {hold_lru, ~hold_lru};
						wr_dty = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			CL_SCAN: if(walk_inv & ~(walk_dty0 | walk_dty1))begin   // cbo range inval / flush: drop the set's lines in the range
						wr_vld = {walk_in1, walk_in0};
						wr_dty = {walk_in1, walk_in0};
					end
			CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty = {walk_way, ~walk_way};
			RECOMP: begin
                        cpu_wr = {hold_lru & hold_cpu_wr, ~hold_lru & hold_cpu_wr};
                        do_lru = 1;
                        dty_i  = hold_cpu_wr;
                        wr_dty = cpu_wr;
						data_vld = 1;
			        end            
		endcase
	end
	
	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input
	always@(*)begin
		if(cs == IDLE)begin
			cache_tag_i = tag_i;
			cache_idx_i = idx_i;
			cache_ofs_i = dcache_data_vld_o ? hold_word_ofs : word_ofs_i;
			cache_mask = mask_i;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = cpu_data_i;end
		else if(cs == LOOKUP)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = hold_data_i;end
		else if(cs == WM)begin //RO cache, tag & data
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == WMEND)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RM)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RMEND)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
		else if(cs == CL_RD || cs == CL_SCAN || cs == CL_WM || cs == CL_WMEND)begin
			cache_tag_i = walk_tag;
			cache_idx_i = walk_idx;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == RECOMP)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = hold_data_i;end
		else begin
			cache_tag_i = 0;
			cache_idx_i = 0;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
	end
	
	
	// WM/RM setting
	always@(*)begin
       rm_vld = 0;
       wm_vld = 0;
       wm_data = 0;
       mem_addr = 0;
	   if(cs == WM)begin
	       wm_vld = 1;
			if(hold_flush | hold_wb)begin
			   wm_data = hold_match1 ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_match1 ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_match1 ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
			else begin
			   wm_data = hold_lru ? mem_data_o1 : mem_data_o0;
			   mem_addr = {hold_lru ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
	   end
	   else if(cs == CL_WM)begin
	       wm_vld = 1;
	       wm_data = walk_way ? mem_data_o1 : mem_data_o0;
	       mem_addr = {walk_tag, walk_idx, 5'd0};
	   end
	   else if(cs == RM)begin
	       rm_vld = 1;
	       mem_addr = {hold_tag_i,hold_idx_i,5'd0};
	   end
    end

	// output logic
    assign dcache_rdy_o = (cs == IDLE);
    
    always@(posedge clk or negedge rst_n)begin
        if(!rst_n)
            data_o_sel <= 0;
        else if(cs == LOOKUP)
            data_o_sel <= lk_match1;
        else if(cs == RECOMP)
            data_o_sel <= hold_lru;
    end
    
    always@(*)begin
            cpu_data_o = data_o_sel ? cpu_data_o1 : cpu_data_o0;
    end
	
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			dcache_data_vld_o <= 0;
		else
			dcache_data_vld_o <= data_vld; 
	end
    

    
    // instance construction //
    lru_1b lru_arr(clk, do_lru, cache_idx_i, lru);
	
    way_32Bx512 way0(
        .clk(clk),
        .cpu_wr(cpu_wr[0]),
        .mem_wr(mem_wr[0]),
		.wr_vld(wr_vld[0]),
		.wr_dty(wr_dty[0]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_i),
        .word_offset(cache_ofs_i),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o0),
        .mem_data_o(mem_data_o0),
        .vld_o(vld_0),
        .dty_o(dty_0),
        .tag_o(tag_0)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .cpu_wr(cpu_wr[1]),
        .mem_wr(mem_wr[1]),
		.wr_vld(wr_vld[1]),
		.wr_dty(wr_dty[1]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_i),
        .word_offset(cache_ofs_i),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o1),
        .mem_data_o(mem_data_o1),
        .vld_o(vld_1),
        .dty_o(dty_1),
        .tag_o(tag_1)
    );
endmodule
