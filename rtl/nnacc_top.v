// nnacc_top.v - INT8 GEMM / fully-connected-layer accelerator.
//
// One job computes   OUT[M][N] = act( requant( A[M][K] * Wt[N][K]^T + bias[N] ) )
// with signed INT8 operands, ACC_W-bit accumulators and INT8 (or INT32) output.
//
// Blocks
//   * register file (memory-mapped slave, see nnacc_regs.vh)
//   * DMA / memory controller: bus master with request/grant handshake and
//     in-order read responses of any latency; BUSB bytes per beat
//   * input buffer and weight buffer (tile_buffer: P banks of block RAM)
//   * skew buffers + P x P output-stationary systolic array (mac_pe)
//   * requantization / activation unit (requant) and write packer
//   * control FSM and performance counters
//
// Tiling: the output is computed in P x P tiles. The full reduction length K
// stays inside each PE's accumulator (no partial sums leave the array). With
// REUSE_A=1 the A tile (P rows of A) is loaded once per tile row and reused
// for all N/P weight tiles; with REUSE_A=0 it is reloaded for every tile
// (used to measure the effect of operand reuse on memory traffic).
//
// Per-tile cycle cost (no memory stalls, 1-cycle read latency):
//   load A   : 1 + ra*K/BUSB + 1          (only when the tile row changes)
//   load bias: 1 + cw + 1                 (if BIAS_EN)
//   load W   : 1 + cw*K/BUSB + 1
//   compute  : 1 + K + 2P + 1
//   drain    : ra*cw + pipeline + flush
// where ra, cw <= P are the valid rows / columns of the tile.
`include "nnacc_regs.vh"

module nnacc_top #(
    parameter P     = 4,      // array is P x P (power of two)
    parameter BUSB  = 4,      // memory bus width in bytes (power of two, >= 4)
    parameter KMAX  = 1024,   // largest K (on-chip buffer depth in bytes per lane)
    parameter ACC_W = 32      // accumulator width (17..32)
) (
    input  wire              clk,
    input  wire              rst,
    // configuration slave (32-bit registers, combinational read)
    input  wire              cfg_sel,
    input  wire              cfg_we,
    input  wire [7:0]        cfg_addr,
    input  wire [31:0]       cfg_wdata,
    output reg  [31:0]       cfg_rdata,
    output wire              irq,
    // memory master
    output reg               mem_req,
    output reg               mem_we,
    output reg  [31:0]       mem_addr,
    output reg  [BUSB*8-1:0] mem_wdata,
    output reg  [BUSB-1:0]   mem_wstrb,
    input  wire              mem_gnt,
    input  wire              mem_rvalid,
    input  wire [BUSB*8-1:0] mem_rdata
);
    localparam LB  = $clog2(BUSB);
    localparam LP  = (P > 1) ? $clog2(P) : 0;
    localparam PW  = (P > 1) ? $clog2(P) : 1;
    localparam KB  = $clog2(KMAX);
    localparam DWB = $clog2(KMAX / BUSB);
    localparam integer CMP_PAD_I = 2*P;
    localparam [15:0]  CMP_PAD   = CMP_PAD_I[15:0];   // compute phase = K + 2P + 1 cycles

    // ------------------------------------------------------------------
    // Registers
    // ------------------------------------------------------------------
    reg        c_relu, c_raw32, c_bias, c_reuse, c_irq;
    reg [31:0] r_a, r_w, r_b, r_o, r_m, r_n, r_k, r_as, r_ws, r_os;
    reg [15:0] r_qm;
    reg [5:0]  r_qs;
    reg        st_busy, st_done, st_err, st_ovf;
    reg [31:0] pc_total, pc_load, pc_comp, pc_drain, pc_rd, pc_wr, pc_tiles;

    wire start = cfg_sel && cfg_we && (cfg_addr == `NNACC_CTRL) && cfg_wdata[0] && !st_busy;
    assign irq = c_irq && st_done;

    always @(*) begin
        case (cfg_addr)
            `NNACC_CTRL:        cfg_rdata = {26'd0, c_irq, c_reuse, c_bias, c_raw32, c_relu, 1'b0};
            `NNACC_STATUS:      cfg_rdata = {28'd0, st_ovf, st_err, st_done, st_busy};
            `NNACC_A_ADDR:      cfg_rdata = r_a;
            `NNACC_W_ADDR:      cfg_rdata = r_w;
            `NNACC_BIAS_ADDR:   cfg_rdata = r_b;
            `NNACC_OUT_ADDR:    cfg_rdata = r_o;
            `NNACC_DIM_M:       cfg_rdata = r_m;
            `NNACC_DIM_N:       cfg_rdata = r_n;
            `NNACC_DIM_K:       cfg_rdata = r_k;
            `NNACC_A_STRIDE:    cfg_rdata = r_as;
            `NNACC_W_STRIDE:    cfg_rdata = r_ws;
            `NNACC_OUT_STRIDE:  cfg_rdata = r_os;
            `NNACC_QUANT:       cfg_rdata = {10'd0, r_qs, r_qm};
            `NNACC_CYC_TOTAL:   cfg_rdata = pc_total;
            `NNACC_CYC_LOAD:    cfg_rdata = pc_load;
            `NNACC_CYC_COMPUTE: cfg_rdata = pc_comp;
            `NNACC_CYC_DRAIN:   cfg_rdata = pc_drain;
            `NNACC_RD_BEATS:    cfg_rdata = pc_rd;
            `NNACC_WR_BEATS:    cfg_rdata = pc_wr;
            `NNACC_TILES:       cfg_rdata = pc_tiles;
            `NNACC_INFO:        cfg_rdata = {8'd1, KB[7:0], BUSB[7:0], P[7:0]};
            default:            cfg_rdata = 32'd0;
        endcase
    end

    // configuration check performed at START
    wire cfg_err = (r_k == 0) || (r_k > KMAX) || (r_k[LB-1:0] != 0) ||
                   (r_m == 0) || (r_n == 0) ||
                   (r_a[LB-1:0] != 0) || (r_w[LB-1:0] != 0) ||
                   (r_as[LB-1:0] != 0) || (r_ws[LB-1:0] != 0) ||
                   (c_bias && (r_b[1:0] != 0)) ||
                   (c_raw32 && ((r_o[1:0] != 0) || (r_os[1:0] != 0))) ||
                   (r_qs > 6'd47);

    // ------------------------------------------------------------------
    // Control FSM state
    // ------------------------------------------------------------------
    localparam S_IDLE = 4'd0, S_LDA = 4'd1, S_LDB = 4'd2, S_LDW = 4'd3, S_CLR = 4'd4,
               S_CMP  = 4'd5, S_DRN = 4'd6, S_FLS = 4'd7, S_NXT = 4'd8, S_CHK = 4'd9;
    reg [3:0]  state;

    reg [31:0] m0, n0;                 // tile origin
    reg [31:0] a_tile, w_tile, b_ptr;  // tile base addresses
    reg [31:0] o_mrow, o_tile;         // output: first row of tile row / tile
    wire [31:0] m_left = r_m - m0, n_left = r_n - n0;
    wire [7:0]  ra_c = (m_left >= P) ? P[7:0] : m_left[7:0]; // valid rows in tile
    wire [7:0]  cw_c = (n_left >= P) ? P[7:0] : n_left[7:0]; // valid cols in tile
    // registered copies (stable long before compute/drain): keep the 32-bit
    // subtract/compare off the operand-masking -> multiplier path
    reg  [7:0]  ra, cw;
    always @(posedge clk) begin
        ra <= ra_c;
        cw <= cw_c;
    end
    wire [31:0] esize = c_raw32 ? 32'd4 : 32'd1;

    // ------------------------------------------------------------------
    // DMA load engine (reads); rows of `ld_beats` beats, `ld_stride` apart
    // ------------------------------------------------------------------
    reg        ld_init;
    reg [7:0]  ld_rows;
    reg [15:0] ld_beats;
    reg [31:0] ld_stride;
    reg [7:0]  rq_row;  reg [15:0] rq_beat; reg [31:0] rq_base, rq_addr; reg rq_done;
    reg [7:0]  rs_row;  reg [15:0] rs_beat; reg [31:0] rs_addr;
    wire       loading  = (state == S_LDA) || (state == S_LDB) || (state == S_LDW);
    wire       ld_req   = loading && !ld_init && !rq_done;
    wire       rs_last  = (rs_row == ld_rows - 8'd1) && (rs_beat == ld_beats - 16'd1);

    // operand buffers
    wire [P*8-1:0] abuf_q, wbuf_q;
    reg  [15:0]    cc;                 // compute cycle counter
    wire           buf_we_a = mem_rvalid && (state == S_LDA);
    wire           buf_we_w = mem_rvalid && (state == S_LDW);
    tile_buffer #(.P(P), .BUSB(BUSB), .KMAX(KMAX)) u_abuf (
        .clk(clk), .we(buf_we_a), .wbank(rs_row[PW-1:0]), .waddr(rs_beat[DWB-1:0]),
        .wdata(mem_rdata), .k(cc[KB-1:0]), .rdata(abuf_q));
    tile_buffer #(.P(P), .BUSB(BUSB), .KMAX(KMAX)) u_wbuf (
        .clk(clk), .we(buf_we_w), .wbank(rs_row[PW-1:0]), .waddr(rs_beat[DWB-1:0]),
        .wdata(mem_rdata), .k(cc[KB-1:0]), .rdata(wbuf_q));

    // bias registers (one per array column)
    reg  [31:0] bias_r [0:P-1];
    wire [31:0] bias_lane;
    generate if (BUSB == 4) begin : g_bl4
        assign bias_lane = mem_rdata[31:0];
    end else begin : g_bln
        assign bias_lane = mem_rdata[rs_addr[LB-1:2]*32 +: 32];
    end endgenerate

    // ------------------------------------------------------------------
    // Compute datapath: buffers -> lane masking -> skew -> array
    // ------------------------------------------------------------------
    // The masked buffer outputs are registered once (a_feed/w_feed) so the
    // block-RAM clock-to-output delay does not share a cycle with the PE
    // multiplier.
    reg            kvalid_q;           // buffer output for a valid k this cycle
    reg  [P*8-1:0] a_feed, w_feed;
    wire [P*8-1:0] a_skew, w_skew;
    integer g;
    always @(posedge clk)
        for (g = 0; g < P; g = g + 1) begin
            a_feed[g*8 +: 8] <= (kvalid_q && (g < ra)) ? abuf_q[g*8 +: 8] : 8'd0;
            w_feed[g*8 +: 8] <= (kvalid_q && (g < cw)) ? wbuf_q[g*8 +: 8] : 8'd0;
        end

    wire arr_clr = (state == S_CLR);
    wire arr_en  = (state == S_CMP);
    wire arr_shift;
    wire [P*ACC_W-1:0] acc_top;
    wire               arr_ovf;
    skew_buffer #(.P(P)) u_skew_a (.clk(clk), .clr(arr_clr), .en(arr_en), .din(a_feed), .dout(a_skew));
    skew_buffer #(.P(P)) u_skew_w (.clk(clk), .clr(arr_clr), .en(arr_en), .din(w_feed), .dout(w_skew));
    systolic_array #(.P(P), .ACC_W(ACC_W)) u_array (
        .clk(clk), .clr(arr_clr), .en(arr_en), .shift(arr_shift),
        .a_left(a_skew), .b_top(w_skew), .acc_top(acc_top), .ovf(arr_ovf));

    // ------------------------------------------------------------------
    // Drain: array -> requant -> write packer -> memory
    // ------------------------------------------------------------------
    reg  [7:0]  dr_row, dr_col;
    reg  [31:0] o_row, o_col;          // address of row / current element
    wire        stall;                 // write packer waits for the memory port
    reg         wb_afull;              // result FIFO almost full (registered)
    wire        draining = (state == S_DRN);
    wire        dr_step  = draining && !wb_afull;
    wire        dr_rowend = (dr_col == cw - 8'd1);
    assign arr_shift = dr_step && dr_rowend;

    wire [ACC_W-1:0] acc_sel  = acc_top[dr_col[PW-1:0]*ACC_W +: ACC_W];
    wire [31:0]      bias_sel = c_bias ? bias_r[dr_col[PW-1:0]] : 32'd0;
    wire             rq_valid, rq_busy;
    wire [31:0]      rq_data, rq_tag;
    requant #(.ACC_W(ACC_W)) u_rq (
        .clk(clk), .rst(rst), .ce(1'b1), .in_valid(dr_step),
        .acc(acc_sel), .bias(bias_sel), .in_tag(o_col), .m(r_qm), .s(r_qs),
        .relu(c_relu), .raw32(c_raw32),
        .out_valid(rq_valid), .out_data(rq_data), .out_tag(rq_tag), .busy(rq_busy));

    wire              pk_req, pk_empty;
    wire [31:0]       pk_addr;
    wire [BUSB*8-1:0] pk_wdata;
    wire [BUSB-1:0]   pk_wstrb;
    // Result FIFO between the requant pipeline and the write packer: memory
    // back-pressure stops the drain through the registered almost-full flag
    // instead of a combinational stall path into the array and requant unit.
    // Threshold: FIFO_DEPTH - (requant latency + 2) leaves room for every
    // result already in flight.
    localparam FIFO_DEPTH = 16, AFULL = FIFO_DEPTH - 9;
    wire [63:0] wb_head;
    wire        wb_empty;
    wire [4:0]  wb_count;
    sync_fifo #(.WIDTH(64), .DEPTH(FIFO_DEPTH)) u_wbfifo (
        .clk(clk), .rst(rst), .push(rq_valid), .wdata({rq_tag, rq_data}),
        .pop(!stall), .rdata(wb_head), .empty(wb_empty), .count(wb_count));
    always @(posedge clk) wb_afull <= rst ? 1'b0 : (wb_count >= AFULL);

    wire              pk_flush = (state == S_FLS) && !rq_busy && wb_empty;
    write_packer #(.BUSB(BUSB)) u_pk (
        .clk(clk), .rst(rst), .in_valid(!wb_empty), .in_addr(wb_head[63:32]), .in_data(wb_head[31:0]),
        .in_word(c_raw32), .flush(pk_flush), .stall(stall), .empty(pk_empty),
        .mem_req(pk_req), .mem_addr(pk_addr), .mem_wdata(pk_wdata), .mem_wstrb(pk_wstrb),
        .mem_gnt(mem_gnt));

    // memory port multiplexer (loads and write-back never overlap)
    always @(*) begin
        if (loading) begin
            mem_req   = ld_req;
            mem_we    = 1'b0;
            mem_addr  = {rq_addr[31:LB], {LB{1'b0}}};
            mem_wdata = {BUSB*8{1'b0}};
            mem_wstrb = {BUSB{1'b0}};
        end else begin
            mem_req   = pk_req;
            mem_we    = pk_req;
            mem_addr  = pk_addr;
            mem_wdata = pk_wdata;
            mem_wstrb = pk_wstrb;
        end
    end

    // ------------------------------------------------------------------
    // Sequencer
    // ------------------------------------------------------------------
    integer bi;
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            c_relu <= 1'b0; c_raw32 <= 1'b0; c_bias <= 1'b0; c_reuse <= 1'b1; c_irq <= 1'b0;
            r_a <= 0; r_w <= 0; r_b <= 0; r_o <= 0; r_m <= 0; r_n <= 0; r_k <= 0;
            r_as <= 0; r_ws <= 0; r_os <= 0; r_qm <= 16'd1; r_qs <= 6'd0;
            st_busy <= 1'b0; st_done <= 1'b0; st_err <= 1'b0; st_ovf <= 1'b0;
            pc_total <= 0; pc_load <= 0; pc_comp <= 0; pc_drain <= 0;
            pc_rd <= 0; pc_wr <= 0; pc_tiles <= 0;
            ld_init <= 1'b0; rq_done <= 1'b1; kvalid_q <= 1'b0; cc <= 16'd0;
            dr_row <= 8'd0; dr_col <= 8'd0;
        end else begin
            // ---------------- register writes (ignored while busy) ----------
            if (cfg_sel && cfg_we && !st_busy) begin
                case (cfg_addr)
                    `NNACC_CTRL: begin
                        c_relu <= cfg_wdata[1]; c_raw32 <= cfg_wdata[2];
                        c_bias <= cfg_wdata[3]; c_reuse <= cfg_wdata[4]; c_irq <= cfg_wdata[5];
                    end
                    `NNACC_A_ADDR:     r_a  <= cfg_wdata;
                    `NNACC_W_ADDR:     r_w  <= cfg_wdata;
                    `NNACC_BIAS_ADDR:  r_b  <= cfg_wdata;
                    `NNACC_OUT_ADDR:   r_o  <= cfg_wdata;
                    `NNACC_DIM_M:      r_m  <= cfg_wdata;
                    `NNACC_DIM_N:      r_n  <= cfg_wdata;
                    `NNACC_DIM_K:      r_k  <= cfg_wdata;
                    `NNACC_A_STRIDE:   r_as <= cfg_wdata;
                    `NNACC_W_STRIDE:   r_ws <= cfg_wdata;
                    `NNACC_OUT_STRIDE: r_os <= cfg_wdata;
                    `NNACC_QUANT:      begin r_qm <= cfg_wdata[15:0]; r_qs <= cfg_wdata[21:16]; end
                    default: ;
                endcase
            end

            // ---------------- performance counters ----------------
            if (st_busy) begin
                pc_total <= pc_total + 1;
                if (loading)                               pc_load  <= pc_load + 1;
                if (state == S_CLR || state == S_CMP)      pc_comp  <= pc_comp + 1;
                if (state == S_DRN || state == S_FLS || state == S_NXT) pc_drain <= pc_drain + 1;
                if (mem_rvalid)                            pc_rd    <= pc_rd + 1;
                if (mem_req && mem_we && mem_gnt)          pc_wr    <= pc_wr + 1;
            end

            // ---------------- load engine: requests ----------------
            if (ld_req && mem_gnt) begin
                if (rq_beat == ld_beats - 16'd1) begin
                    rq_beat <= 16'd0;
                    rq_row  <= rq_row + 8'd1;
                    rq_base <= rq_base + ld_stride;
                    rq_addr <= rq_base + ld_stride;
                    if (rq_row == ld_rows - 8'd1) rq_done <= 1'b1;
                end else begin
                    rq_beat <= rq_beat + 16'd1;
                    rq_addr <= rq_addr + BUSB;
                end
            end

            kvalid_q <= arr_en && (cc < r_k[15:0]);

            case (state)
            S_IDLE: if (start) begin
                st_done <= 1'b0; st_ovf <= 1'b0;
                pc_total <= 0; pc_load <= 0; pc_comp <= 0; pc_drain <= 0;
                pc_rd <= 0; pc_wr <= 0; pc_tiles <= 0;
                c_relu <= cfg_wdata[1]; c_raw32 <= cfg_wdata[2];
                c_bias <= cfg_wdata[3]; c_reuse <= cfg_wdata[4]; c_irq <= cfg_wdata[5];
                st_err  <= 1'b0;
                st_busy <= 1'b1;
                m0 <= 0; n0 <= 0;
                a_tile <= r_a; w_tile <= r_w; b_ptr <= r_b; o_mrow <= r_o; o_tile <= r_o;
                state <= S_CHK;
            end

            // configuration check (one cycle, after the CTRL bits are latched)
            S_CHK: if (cfg_err) begin
                // configuration rejected before any memory access
                st_err <= 1'b1; st_done <= 1'b1; st_busy <= 1'b0; state <= S_IDLE;
            end else begin
                state <= S_LDA; ld_init <= 1'b1;
            end

            S_LDA, S_LDB, S_LDW: begin
                if (ld_init) begin
                    ld_init <= 1'b0;
                    rq_row <= 8'd0; rq_beat <= 16'd0; rq_done <= 1'b0;
                    rs_row <= 8'd0; rs_beat <= 16'd0;
                    case (state)
                    S_LDA: begin ld_rows <= ra_c; ld_beats <= r_k[15:0] >> LB; ld_stride <= r_as;
                                 rq_base <= a_tile; rq_addr <= a_tile; rs_addr <= a_tile; end
                    S_LDB: begin ld_rows <= cw_c; ld_beats <= 16'd1; ld_stride <= 32'd4;
                                 rq_base <= b_ptr;  rq_addr <= b_ptr;  rs_addr <= b_ptr;  end
                    default: begin ld_rows <= cw_c; ld_beats <= r_k[15:0] >> LB; ld_stride <= r_ws;
                                 rq_base <= w_tile; rq_addr <= w_tile; rs_addr <= w_tile; end
                    endcase
                end else if (mem_rvalid) begin
                    if (state == S_LDB) bias_r[rs_row[PW-1:0]] <= bias_lane;
                    if (rs_beat == ld_beats - 16'd1) begin
                        rs_beat <= 16'd0; rs_row <= rs_row + 8'd1;
                        rs_addr <= rs_addr + ld_stride;   // only used for bias lanes
                    end else begin
                        rs_beat <= rs_beat + 16'd1;
                    end
                    if (rs_last) begin
                        if (state == S_LDA) begin
                            state <= c_bias ? S_LDB : S_LDW; ld_init <= 1'b1;
                        end else if (state == S_LDB) begin
                            state <= S_LDW; ld_init <= 1'b1;
                        end else begin
                            state <= S_CLR;
                        end
                    end
                end
            end

            S_CLR: begin
                cc <= 16'd0; pc_tiles <= pc_tiles + 1; state <= S_CMP;
            end

            S_CMP: begin
                cc <= cc + 16'd1;
                if (cc == r_k[15:0] + CMP_PAD) begin
                    st_ovf <= st_ovf | arr_ovf;
                    state  <= S_DRN;
                    dr_row <= 8'd0; dr_col <= 8'd0;
                    o_row  <= o_tile; o_col <= o_tile;
                end
            end

            S_DRN: if (!wb_afull) begin
                if (dr_rowend) begin
                    dr_col <= 8'd0;
                    dr_row <= dr_row + 8'd1;
                    o_row  <= o_row + r_os;
                    o_col  <= o_row + r_os;
                    if (dr_row == ra - 8'd1) state <= S_FLS;
                end else begin
                    dr_col <= dr_col + 8'd1;
                    o_col  <= o_col + esize;
                end
            end

            S_FLS: if (!rq_busy && wb_empty && pk_empty) state <= S_NXT;

            S_NXT: begin
                if (n0 + P < r_n) begin
                    n0     <= n0 + P;
                    w_tile <= w_tile + (r_ws << LP);
                    b_ptr  <= b_ptr + (P * 4);
                    o_tile <= o_tile + (esize << LP);
                    state  <= c_reuse ? (c_bias ? S_LDB : S_LDW) : S_LDA;
                    ld_init <= 1'b1;
                end else if (m0 + P < r_m) begin
                    n0     <= 0;
                    m0     <= m0 + P;
                    w_tile <= r_w;
                    b_ptr  <= r_b;
                    a_tile <= a_tile + (r_as << LP);
                    o_mrow <= o_mrow + (r_os << LP);
                    o_tile <= o_mrow + (r_os << LP);
                    state  <= S_LDA; ld_init <= 1'b1;
                end else begin
                    st_busy <= 1'b0; st_done <= 1'b1; state <= S_IDLE;
                end
            end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
