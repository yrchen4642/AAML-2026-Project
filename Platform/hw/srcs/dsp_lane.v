`timescale 1ns / 1ps

// dot_array 一個 lane 的乘加（v3 Opt K 從 dot_array.v 拆出來）：
//   q_o <= a·b + (acc_i ? q_o : 2^15)
// a、b 先存一級（clr_i = 1 時存 0），acc_i 和 a_i、b_i 同一個 cycle 給。
// acc_i = 0 是原本的 dot_array：乘積加 2^15，後面拆成兩個 field。
// acc_i = 1 給 RUN_SP：同一個 DSP 累加，最後的值要減掉一開始的 2^15。
//
// 合成時直接放一個 DSP48E1，Z 輸入用 OPMODE 選 P 或 C（C 固定是 2^15），累加不用 LUT。
// 讓 Vivado 自己推的話，可能會把 P 拉出來經過 LUT 選完再接回 C。simulation 和 lint 用下面的行為描述。
module dsp_lane (
    input                       clk,
    input                       clr_i,
    input                       acc_i,
    input      signed [24:0]    a_i,
    input      signed [ 8:0]    b_i,
    output     signed [33:0]    q_o
);

`ifdef SYNTHESIS
    wire [47:0] p;

    assign q_o = p[33:0];

    DSP48E1 #(
        .A_INPUT            ("DIRECT"),
        .B_INPUT            ("DIRECT"),
        .USE_DPORT          ("FALSE"),
        .USE_MULT           ("MULTIPLY"),
        .USE_SIMD           ("ONE48"),
        .AUTORESET_PATDET   ("NO_RESET"),
        .MASK               (48'h3fffffffffff),
        .PATTERN            (48'h000000000000),
        .SEL_MASK           ("MASK"),
        .SEL_PATTERN        ("PATTERN"),
        .USE_PATTERN_DETECT ("NO_PATDET"),
        .ACASCREG           (1),
        .ADREG              (1),
        .ALUMODEREG         (0),
        .AREG               (1),
        .BCASCREG           (1),
        .BREG               (1),
        .CARRYINREG         (0),
        .CARRYINSELREG      (0),
        .CREG               (0),
        .DREG               (1),
        .INMODEREG          (0),
        .MREG               (0),
        .OPMODEREG          (1),
        .PREG               (1)
    ) u_dsp (
        .CLK            (clk),
        .A              ({{5{a_i[24]}}, a_i}),
        .B              ({{9{b_i[8]}}, b_i}),
        .C              (48'd32768),
        .D              (25'd0),
        .OPMODE         ({2'b01, !acc_i, 4'b0101}),     // X、Y = M，Z = P（010）或 C（011）
        .ALUMODE        (4'b0000),
        .CARRYIN        (1'b0),
        .CARRYINSEL     (3'b000),
        .INMODE         (5'b00000),
        .ACIN           (30'd0),
        .BCIN           (18'd0),
        .PCIN           (48'd0),
        .CARRYCASCIN    (1'b0),
        .MULTSIGNIN     (1'b0),
        .CEA1           (1'b0),
        .CEA2           (1'b1),
        .CEAD           (1'b0),
        .CEALUMODE      (1'b0),
        .CEB1           (1'b0),
        .CEB2           (1'b1),
        .CEC            (1'b0),
        .CECARRYIN      (1'b0),
        .CECTRL         (1'b1),
        .CED            (1'b0),
        .CEINMODE       (1'b0),
        .CEM            (1'b0),
        .CEP            (1'b1),
        .RSTA           (clr_i),
        .RSTB           (clr_i),
        .RSTALLCARRYIN  (1'b0),
        .RSTALUMODE     (1'b0),
        .RSTC           (1'b0),
        .RSTCTRL        (1'b0),
        .RSTD           (1'b0),
        .RSTINMODE      (1'b0),
        .RSTM           (1'b0),
        .RSTP           (1'b0),
        .P              (p),
        .ACOUT          (),
        .BCOUT          (),
        .PCOUT          (),
        .CARRYCASCOUT   (),
        .CARRYOUT       (),
        .MULTSIGNOUT    (),
        .OVERFLOW       (),
        .UNDERFLOW      (),
        .PATTERNDETECT  (),
        .PATTERNBDETECT ()
    );
`else
    reg signed [24:0] a_r;
    reg signed [ 8:0] b_r;
    reg               acc_r;
    reg signed [33:0] q_r;

    always @(posedge clk) begin
        a_r   <= clr_i ? 25'sd0 : a_i;
        b_r   <= clr_i ? 9'sd0  : b_i;
        acc_r <= acc_i;
        q_r   <= a_r * b_r + (acc_r ? q_r : 34'sd32768);
    end

    assign q_o = q_r;
`endif

endmodule
