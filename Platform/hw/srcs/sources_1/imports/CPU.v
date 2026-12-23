`timescale 1ns / 1ps

module CPU(
    input         clk,
    input         rst_n,

    //---------------------------------------------------
    // I-Cache Bus (256-bit)
    //---------------------------------------------------
    input         ibus_rm_rdy,
    input         ibus_rm_success,
    input         ibus_rm_complete,
    input [255:0] ibus_rm_data,
    output        ibus_req_rm,
    output [31:0] ibus_rm_addr,

    //---------------------------------------------------
    // D-Cache Bus (256-bit)
    //---------------------------------------------------
    output [31:0]  dbus_rm_addr,
    input          dbus_rm_rdy,
    input  [255:0] dbus_rm_data,
    input          dbus_rm_success,
    input          dbus_rm_complete,
    output         dbus_rm_vld,
    
    input          dbus_wm_rdy,
    output [255:0] dbus_wm_data,
    output         dbus_wm_vld,
    input          dbus_wm_success,
    input          dbus_wm_complete,

    //---------------------------------------------------
    // MMIO AXI4-Lite Interface
    //---------------------------------------------------
    output        m_axi_lite_awvalid,
    input         m_axi_lite_awready,
    output [31:0] m_axi_lite_awaddr,
    output        m_axi_lite_wvalid,
    input         m_axi_lite_wready,
    output [31:0] m_axi_lite_wdata,
    output [ 3:0] m_axi_lite_wstrb,
    input         m_axi_lite_bvalid,
    output        m_axi_lite_bready,
    input  [ 1:0] m_axi_lite_bresp,
    output        m_axi_lite_arvalid,
    input         m_axi_lite_arready,
    output [31:0] m_axi_lite_araddr,
    input         m_axi_lite_rvalid,
    output        m_axi_lite_rready,
    input  [31:0] m_axi_lite_rdata,
    input  [ 1:0] m_axi_lite_rresp,

    //---------------------------------------------------
    // NPU Interface
    //---------------------------------------------------
    output [31:0] npu_rs1,
    output [31:0] npu_rs2,
    input  [31:0] npu_out,
    output        npu_start,
    input         npu_done,
    output [3:0]  npu_funct3,
    output [31:0] npu_funct7
);

    wire        cpu_req_inst;
    wire        cpu_inst_rdy;
    wire [31:0] cpu_inst_pc;
    wire [31:0] cpu_inst_data;
    wire        cpu_inst_pred_taken;

    wire        cpu_redirect_valid;
    wire [31:0] cpu_redirect_pc;

    wire        cpu_invalidate;
    wire        cpu_invalid_complete;
    wire        cpu_ifetch_hold;       // fence.i: I-cache refills wait for the D-cache writeback walk
    wire        fe_req_rm;

    wire        cpu_resolve_valid;
    wire        cpu_resolve_is_branch;
    wire        cpu_resolve_is_jump;
    wire        cpu_resolve_taken;
    wire [31:0] cpu_resolve_pc;
    wire [31:0] cpu_resolve_target;

    // v3 Opt J: 2-stage synchronous reset pipeline for Frontend and Backend so
    // cpu_psr (top of die) no longer has a single-hop cross-die async recovery
    // path to distant CPU reset pins (-0.027ns @ 90 MHz). Both halves enter and
    // leave reset on the exact same clock edge (cpu_psr holds rst_n=0 >=16 cyc).
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_s1_fe_n = 1'b0;
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_s1_be_n = 1'b0;
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_fe_n    = 1'b0;
    (* equivalent_register_removal = "no" *) (* keep = "true" *) reg rst_be_n    = 1'b0;
    always @(posedge clk) begin
        rst_s1_fe_n <= rst_n;
        rst_s1_be_n <= rst_n;
        rst_fe_n    <= rst_s1_fe_n;
        rst_be_n    <= rst_s1_be_n;
    end

    // v3 Opt J: register Backend -> Frontend redirect/invalidate/resolve signals
    // by 1 cycle to cut the 14.35ns cross-chip WB->EX->Frontend critical paths
    // (m_icache / m_fetch_ctrl / m_btb / m_inst_buf). While fe_redirect_valid_r
    // is high (the 1 cycle Frontend is flushing & loading redirect_pc), gate
    // inst_rdy_i into Backend to 0 so no pre-redirect instruction can be consumed.
    reg        fe_redirect_valid_r;
    reg [31:0] fe_redirect_pc_r;
    reg        fe_invalidate_r;
    reg        fe_resolve_valid_r;
    reg        fe_resolve_is_branch_r;
    reg        fe_resolve_is_jump_r;
    reg        fe_resolve_taken_r;
    reg [31:0] fe_resolve_pc_r;
    reg [31:0] fe_resolve_target_r;

    always @(posedge clk or negedge rst_be_n) begin
        if (!rst_be_n) begin
            fe_redirect_valid_r    <= 1'b0;
            fe_redirect_pc_r       <= 32'd0;
            fe_invalidate_r        <= 1'b0;
            fe_resolve_valid_r     <= 1'b0;
            fe_resolve_is_branch_r <= 1'b0;
            fe_resolve_is_jump_r   <= 1'b0;
            fe_resolve_taken_r     <= 1'b0;
            fe_resolve_pc_r        <= 32'd0;
            fe_resolve_target_r    <= 32'd0;
        end else begin
            fe_redirect_valid_r    <= cpu_redirect_valid;
            fe_redirect_pc_r       <= cpu_redirect_pc;
            fe_invalidate_r        <= cpu_invalidate;
            fe_resolve_valid_r     <= cpu_resolve_valid;
            fe_resolve_is_branch_r <= cpu_resolve_is_branch;
            fe_resolve_is_jump_r   <= cpu_resolve_is_jump;
            fe_resolve_taken_r     <= cpu_resolve_taken;
            fe_resolve_pc_r        <= cpu_resolve_pc;
            fe_resolve_target_r    <= cpu_resolve_target;
        end
    end

    Frontend_top u_Frontend (
        .clk              (clk),
        .rst_n            (rst_fe_n),

        .redirect_valid_i (fe_redirect_valid_r),
        .redirect_pc_i    (fe_redirect_pc_r),
        .resolve_valid_i  (fe_resolve_valid_r),
        .resolve_is_branch_i(fe_resolve_is_branch_r),
        .resolve_is_jump_i(fe_resolve_is_jump_r),
        .resolve_taken_i  (fe_resolve_taken_r),
        .resolve_pc_i     (fe_resolve_pc_r),
        .resolve_target_i (fe_resolve_target_r),
        .invalidate_i     (fe_invalidate_r),
        .invalid_complete (cpu_invalid_complete),
        
        .req_inst_i       (cpu_req_inst),
        .inst_rdy_o       (cpu_inst_rdy),
        .inst_pc_o        (cpu_inst_pc),
        .inst_o           (cpu_inst_data),
        .inst_pred_taken_o(cpu_inst_pred_taken),

        .rm_rdy           (ibus_rm_rdy & ~cpu_ifetch_hold),
        .rm_success       (ibus_rm_success),
        .rm_complete      (ibus_rm_complete),
        .rm_data          (ibus_rm_data),
        .req_rm           (fe_req_rm),
        .rm_addr          (ibus_rm_addr)
    );

    Backend_top u_Backend (
        .clk              (clk),
        .rst_n            (rst_be_n),

        .inst_rdy_i       (cpu_inst_rdy & ~fe_redirect_valid_r),
        .inst_pc_i        (cpu_inst_pc),
        .inst_i           (cpu_inst_data),
        .inst_pred_taken_i(cpu_inst_pred_taken),
        .req_inst_o       (cpu_req_inst),
        
        .redirect_valid_o (cpu_redirect_valid),
        .redirect_pc_o    (cpu_redirect_pc),
        .invalidate_o     (cpu_invalidate),
        .invalid_complete_i(cpu_invalid_complete),
        .ifetch_hold_o    (cpu_ifetch_hold),
        .resolve_valid_o  (cpu_resolve_valid),
        .resolve_is_branch_o(cpu_resolve_is_branch),
        .resolve_is_jump_o(cpu_resolve_is_jump),
        .resolve_taken_o  (cpu_resolve_taken),
        .resolve_pc_o     (cpu_resolve_pc),
        .resolve_target_o (cpu_resolve_target),

        .dbus_rm_addr       (dbus_rm_addr),
        .dbus_rm_rdy        (dbus_rm_rdy),
        .dbus_rm_data       (dbus_rm_data),
        .dbus_rm_success    (dbus_rm_success),
        .dbus_rm_complete   (dbus_rm_complete),
        .dbus_rm_vld        (dbus_rm_vld),
        
        .dbus_wm_rdy        (dbus_wm_rdy),
        .dbus_wm_data       (dbus_wm_data),
        .dbus_wm_vld        (dbus_wm_vld),
        .dbus_wm_success    (dbus_wm_success),
        .dbus_wm_complete   (dbus_wm_complete),
        
        .m_axi_lite_awvalid (m_axi_lite_awvalid),
        .m_axi_lite_awready (m_axi_lite_awready),
        .m_axi_lite_awaddr  (m_axi_lite_awaddr),
        .m_axi_lite_wvalid  (m_axi_lite_wvalid),
        .m_axi_lite_wready  (m_axi_lite_wready),
        .m_axi_lite_wdata   (m_axi_lite_wdata),
        .m_axi_lite_wstrb   (m_axi_lite_wstrb),
        .m_axi_lite_bvalid  (m_axi_lite_bvalid),
        .m_axi_lite_bready  (m_axi_lite_bready),
        .m_axi_lite_bresp   (m_axi_lite_bresp),
        .m_axi_lite_arvalid (m_axi_lite_arvalid),
        .m_axi_lite_arready (m_axi_lite_arready),
        .m_axi_lite_araddr  (m_axi_lite_araddr),
        .m_axi_lite_rvalid  (m_axi_lite_rvalid),
        .m_axi_lite_rready  (m_axi_lite_rready),
        .m_axi_lite_rdata   (m_axi_lite_rdata),
        .m_axi_lite_rresp   (m_axi_lite_rresp),

        .rs1_o            (npu_rs1),
        .rs2_o            (npu_rs2),
        .NPU_out          (npu_out),
        .NPU_start        (npu_start),
        .NPU_done         (npu_done),
        .funct3_o         (npu_funct3),
        .funct7_o         (npu_funct7)
    );

    assign ibus_req_rm = fe_req_rm & ~cpu_ifetch_hold;

endmodule
