// rv32i_pipe.v - classic 5-stage in-order RV32I pipeline: IF ID EX MEM WB.
//
//  * Full forwarding EX/MEM->EX and MEM/WB->EX; the register file is
//    write-first so WB->ID needs no extra path.
//  * Load-use hazard: one-cycle stall.
//  * JAL is redirected in ID (1-cycle bubble) unless already predicted.
//  * Branches and JALR resolve in EX (2-cycle penalty on a mispredict).
//  * Branch handling is selected with the BP parameter (see rv_bpred.v);
//    BP=1 adds a backward-taken / forward-not-taken rule in ID.
//  * ECALL/EBREAK/illegal instructions stop fetch and raise `trap` at WB.
//
// Same ports as rv32i_single, so both cores share one testbench.
`include "rv32i_defs.vh"

module rv32i_pipe #(
    parameter [31:0] RESET_PC = 32'h0000_0000,
    parameter BP        = 4,
    parameter BTB_BITS  = 6,
    parameter PHT_BITS  = 8,
    parameter GHR_BITS  = 8,
    parameter RAS_DEPTH = 4
) (
    input  wire        clk,
    input  wire        rst,
    output wire [31:0] imem_addr,
    input  wire [31:0] imem_rdata,
    output wire [31:0] dmem_addr,
    output wire [31:0] dmem_wdata,
    output wire [3:0]  dmem_wstrb,
    output wire        dmem_rd,
    input  wire [31:0] dmem_rdata,
    output reg         trap,
    output wire        rvfi_valid,
    output wire [31:0] rvfi_pc,
    output wire [31:0] rvfi_insn,
    output wire [4:0]  rvfi_rd,
    output wire [31:0] rvfi_rd_wdata,
    output wire [31:0] rvfi_mem_addr,
    output wire [31:0] rvfi_mem_wdata,
    output wire [3:0]  rvfi_mem_wmask
);
    // =====================================================================
    // Pipeline registers
    // =====================================================================
    // IF/ID
    reg        d_valid;
    reg [31:0] d_pc, d_inst, d_ptgt;
    reg        d_ptaken;
    reg [PHT_BITS-1:0] d_pidx;
    // ID/EX
    reg        e_valid, e_reg_we, e_b_imm, e_mem_rd, e_mem_wr, e_illegal, e_ptaken;
    reg [31:0] e_pc, e_inst, e_imm, e_rs1v, e_rs2v, e_ptgt;
    reg [4:0]  e_rs1, e_rs2, e_rd;
    reg [1:0]  e_a_sel, e_wb_sel;
    reg [3:0]  e_alu_op;
    reg [2:0]  e_funct3, e_cf;
    reg        e_is_jal, e_is_jalr;
    reg [PHT_BITS-1:0] e_pidx;
    // EX/MEM
    reg        m_valid, m_reg_we, m_mem_rd, m_mem_wr, m_illegal;
    reg [31:0] m_pc, m_inst, m_alu, m_pc4, m_sdata;
    reg [4:0]  m_rd;
    reg [1:0]  m_wb_sel;
    reg [2:0]  m_funct3;
    // MEM/WB
    reg        w_valid, w_reg_we, w_illegal;
    reg [31:0] w_pc, w_inst, w_val, w_maddr, w_mwdata;
    reg [3:0]  w_mwmask;
    reg [4:0]  w_rd;

    reg        halt_pending;   // an ECALL/EBREAK/illegal instruction is in flight

    // =====================================================================
    // IF
    // =====================================================================
    reg  [31:0] pc;
    assign imem_addr = pc;

    wire        bp_taken;
    wire [31:0] bp_target;
    wire [PHT_BITS-1:0] bp_idx;

    // control signals produced further down (declared here)
    wire        stall;          // load-use hazard: hold IF and ID
    wire        ex_flush;       // EX found a misprediction
    wire [31:0] ex_redirect;
    wire        id_redirect;    // ID redirects fetch (JAL / BTFN)
    wire [31:0] id_target;
    wire        id_halt;        // ID holds an ECALL/EBREAK/illegal instruction
    wire        ex_taken;
    wire [31:0] ex_target;
    wire        id_jal_fix;     // JAL in ID that fetch did not predict
    wire [2:0]  d_cf;

    wire        if_fire = !stall && !ex_flush && !id_redirect && !id_halt && !halt_pending;

    rv_bpred #(.BP(BP), .BTB_BITS(BTB_BITS), .PHT_BITS(PHT_BITS),
               .GHR_BITS(GHR_BITS), .RAS_DEPTH(RAS_DEPTH)) u_bp (
        .clk(clk), .rst(rst),
        .if_pc(pc), .if_fire(if_fire),
        .id_call(id_redirect && id_jal_fix && d_cf == `CF_CALL), .id_pc(d_pc),
        .pred_taken(bp_taken), .pred_target(bp_target), .pred_idx(bp_idx),
        .ex_valid(e_valid), .ex_pc(e_pc), .ex_cf(e_cf), .ex_taken(ex_taken),
        .ex_target(ex_target), .ex_idx(e_pidx), .ex_flush(ex_flush)
    );

    always @(posedge clk) begin
        if (rst)                         pc <= RESET_PC;
        else if (ex_flush)               pc <= ex_redirect;
        else if (stall || halt_pending || id_halt) pc <= pc;
        else if (id_redirect)            pc <= id_target;
        else                             pc <= bp_taken ? bp_target : pc + 32'd4;
    end

    always @(posedge clk) begin
        if (rst || ex_flush || (!stall && (id_redirect || id_halt || halt_pending))) begin
            d_valid <= 1'b0;
        end else if (!stall) begin
            d_valid  <= 1'b1;
            d_pc     <= pc;
            d_inst   <= imem_rdata;
            d_ptaken <= bp_taken;
            d_ptgt   <= bp_target;
            d_pidx   <= bp_idx;
        end
    end

    // =====================================================================
    // ID
    // =====================================================================
    wire [31:0] d_imm;
    wire [4:0]  d_rs1, d_rs2, d_rd;
    wire        d_uses_rs1, d_uses_rs2, d_reg_we, d_b_imm, d_mem_rd, d_mem_wr, d_illegal, d_is_system;
    wire [1:0]  d_a_sel, d_wb_sel;
    wire [3:0]  d_alu_op;
    wire [2:0]  d_funct3;

    rv_decode u_dec (
        .inst(d_inst), .imm(d_imm), .rs1(d_rs1), .rs2(d_rs2), .rd(d_rd),
        .uses_rs1(d_uses_rs1), .uses_rs2(d_uses_rs2), .reg_we(d_reg_we),
        .a_sel(d_a_sel), .b_imm(d_b_imm), .alu_op(d_alu_op), .wb_sel(d_wb_sel),
        .mem_rd(d_mem_rd), .mem_wr(d_mem_wr), .funct3(d_funct3), .cf(d_cf),
        .illegal(d_illegal), .is_system(d_is_system)
    );

    wire [31:0] d_rs1v, d_rs2v;
    wire        wb_we = w_valid && w_reg_we && !w_illegal;
    rv_regfile #(.WRITE_FIRST(1)) u_rf (
        .clk(clk), .ra1(d_rs1), .ra2(d_rs2), .rd1(d_rs1v), .rd2(d_rs2v),
        .we(wb_we), .wa(w_rd), .wd(w_val)
    );

    wire d_is_jal  = (d_inst[6:0] == `OP_JAL);
    wire d_is_jalr = (d_inst[6:0] == `OP_JALR);
    wire d_is_br   = (d_inst[6:0] == `OP_BRANCH);

    // load-use hazard
    assign stall = d_valid && e_valid && e_mem_rd && (e_rd != 5'd0) &&
                   ((d_uses_rs1 && d_rs1 == e_rd) || (d_uses_rs2 && d_rs2 == e_rd)) && !ex_flush;

    // ID-stage redirects
    wire [31:0] d_br_target = d_pc + d_imm;
    assign id_jal_fix = d_is_jal && !(d_ptaken && d_ptgt == d_br_target);
    wire id_btfn     = (BP == 1) && d_is_br && d_imm[31] && !d_ptaken;
    wire d_live      = d_valid && !stall && !ex_flush;
    assign id_redirect = d_live && (id_jal_fix || id_btfn);
    assign id_target   = d_br_target;
    assign id_halt     = d_valid && !ex_flush && d_illegal;

    // prediction passed to EX (updated when ID redirected)
    wire        d_ptaken_out = (id_jal_fix || id_btfn) ? 1'b1 : d_ptaken;
    wire [31:0] d_ptgt_out   = (id_jal_fix || id_btfn) ? d_br_target : d_ptgt;

    always @(posedge clk) begin
        if (rst || ex_flush || stall || !d_valid) begin
            e_valid <= 1'b0;
            e_reg_we <= 1'b0; e_mem_rd <= 1'b0; e_mem_wr <= 1'b0; e_illegal <= 1'b0;
            e_cf <= `CF_NONE; e_ptaken <= 1'b0; e_is_jal <= 1'b0; e_is_jalr <= 1'b0;
        end else begin
            e_valid   <= 1'b1;
            e_pc      <= d_pc;     e_inst   <= d_inst;  e_imm    <= d_imm;
            e_rs1v    <= d_rs1v;   e_rs2v   <= d_rs2v;
            e_rs1     <= d_uses_rs1 ? d_rs1 : 5'd0;
            e_rs2     <= d_uses_rs2 ? d_rs2 : 5'd0;
            e_rd      <= d_rd;     e_reg_we <= d_reg_we && !d_illegal;
            e_a_sel   <= d_a_sel;  e_b_imm  <= d_b_imm; e_alu_op <= d_alu_op;
            e_wb_sel  <= d_wb_sel; e_mem_rd <= d_mem_rd && !d_illegal;
            e_mem_wr  <= d_mem_wr && !d_illegal;        e_funct3 <= d_funct3;
            e_cf      <= d_illegal ? `CF_NONE : d_cf;
            e_illegal <= d_illegal;
            e_is_jal  <= d_is_jal && !d_illegal;
            e_is_jalr <= d_is_jalr && !d_illegal;
            e_ptaken  <= d_ptaken_out; e_ptgt <= d_ptgt_out; e_pidx <= d_pidx;
        end
    end

    always @(posedge clk) begin
        if (rst) halt_pending <= 1'b0;
        else if (id_halt && !stall) halt_pending <= 1'b1;
    end

    // =====================================================================
    // EX
    // =====================================================================
    wire [31:0] m_fwd = (m_wb_sel == `WB_PC4) ? m_pc4 : m_alu;
    wire fa_m = m_valid && m_reg_we && (m_rd != 5'd0) && (m_rd == e_rs1);
    wire fb_m = m_valid && m_reg_we && (m_rd != 5'd0) && (m_rd == e_rs2);
    wire fa_w = wb_we && (w_rd != 5'd0) && (w_rd == e_rs1);
    wire fb_w = wb_we && (w_rd != 5'd0) && (w_rd == e_rs2);
    wire [31:0] ex_a = fa_m ? m_fwd : fa_w ? w_val : e_rs1v;
    wire [31:0] ex_b = fb_m ? m_fwd : fb_w ? w_val : e_rs2v;

    wire [31:0] alu_a = (e_a_sel == `A_PC) ? e_pc : (e_a_sel == `A_ZERO) ? 32'd0 : ex_a;
    wire [31:0] alu_b = e_b_imm ? e_imm : ex_b;
    wire [31:0] alu_y;
    rv_alu u_alu (.a(alu_a), .b(alu_b), .op(e_alu_op), .y(alu_y));

    wire br_cond;
    rv_branch_cmp u_bc (.funct3(e_funct3), .a(ex_a), .b(ex_b), .taken(br_cond));

    wire [31:0] e_pc4 = e_pc + 32'd4;
    assign ex_taken  = e_is_jal || e_is_jalr || (e_cf == `CF_BRANCH && br_cond);
    assign ex_target = e_is_jalr ? ((ex_a + e_imm) & ~32'd1) : (e_pc + e_imm);

    wire ex_mispred = e_valid && ((e_ptaken != ex_taken) || (ex_taken && e_ptgt != ex_target));
    assign ex_flush    = ex_mispred;
    assign ex_redirect = ex_taken ? ex_target : e_pc4;

    always @(posedge clk) begin
        if (rst || !e_valid) begin
            m_valid <= 1'b0; m_reg_we <= 1'b0; m_mem_rd <= 1'b0; m_mem_wr <= 1'b0; m_illegal <= 1'b0;
        end else begin
            m_valid  <= 1'b1;
            m_pc     <= e_pc;     m_inst   <= e_inst;  m_alu <= alu_y; m_pc4 <= e_pc4;
            m_sdata  <= ex_b;     m_rd     <= e_rd;    m_reg_we <= e_reg_we;
            m_wb_sel <= e_wb_sel; m_mem_rd <= e_mem_rd; m_mem_wr <= e_mem_wr;
            m_funct3 <= e_funct3; m_illegal <= e_illegal;
        end
    end

    // =====================================================================
    // MEM
    // =====================================================================
    assign dmem_addr = m_alu;
    assign dmem_rd   = m_valid && m_mem_rd;
    rv_store_align u_st (.funct3(m_funct3), .addr_lo(m_alu[1:0]), .data(m_sdata),
                         .en(m_valid && m_mem_wr), .wdata(dmem_wdata), .wstrb(dmem_wstrb));
    wire [31:0] load_val;
    rv_load_extend u_ld (.funct3(m_funct3), .addr_lo(m_alu[1:0]), .rdata(dmem_rdata), .value(load_val));
    wire [31:0] m_val = (m_wb_sel == `WB_MEM) ? load_val : m_fwd;

    always @(posedge clk) begin
        if (rst || !m_valid) begin
            w_valid <= 1'b0; w_reg_we <= 1'b0; w_illegal <= 1'b0; w_mwmask <= 4'd0;
        end else begin
            w_valid  <= 1'b1;
            w_pc     <= m_pc;   w_inst  <= m_inst; w_rd <= m_rd; w_reg_we <= m_reg_we;
            w_val    <= m_val;  w_illegal <= m_illegal;
            w_maddr  <= m_alu;  w_mwdata  <= dmem_wdata; w_mwmask <= dmem_wstrb;
        end
    end

    // =====================================================================
    // WB
    // =====================================================================
    always @(posedge clk) begin
        if (rst) trap <= 1'b0;
        else if (w_valid && w_illegal) trap <= 1'b1;
    end

    assign rvfi_valid     = w_valid && !w_illegal && !trap;
    assign rvfi_pc        = w_pc;
    assign rvfi_insn      = w_inst;
    assign rvfi_rd        = (w_reg_we && w_rd != 5'd0) ? w_rd : 5'd0;
    assign rvfi_rd_wdata  = (w_reg_we && w_rd != 5'd0) ? w_val : 32'd0;
    assign rvfi_mem_addr  = w_maddr;
    assign rvfi_mem_wdata = w_mwdata;
    assign rvfi_mem_wmask = w_mwmask;

    // =====================================================================
    // Performance events (one-cycle pulses, counted by the testbench)
    // =====================================================================
    wire ev_loaduse      = stall;
    wire ev_branch       = e_valid && (e_cf == `CF_BRANCH);
    wire ev_br_mispred   = ev_branch && ex_mispred;
    wire ev_jump         = e_valid && (e_is_jal || e_is_jalr);
    wire ev_jalr         = e_valid && e_is_jalr;
    wire ev_jalr_mispred = ev_jalr && ex_mispred;
    wire ev_id_redirect  = id_redirect;
    wire ev_ex_flush     = ex_flush;
endmodule
