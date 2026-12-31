"""Pure raw ARM64 + NEON 128-bit FP64 SIMD binary panel (`xtlogit`) kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Supports all three `XTLOGT01` panel binary modes:
  - Mode 0: Rabe-Hesketh & Skrondal Adaptive Gauss-Hermite Quadrature `xtlogit, re`
            with 2-wide 128-bit NEON FP64 vectorized quadrature evaluation, BFGS +
            Newton polish, OIM VCE, `sigma_u`, `rho`, and LR test vs pooled logit.
  - Mode 1: Chamberlain (1980) Conditional Fixed-Effects Logit (`xtlogit, fe` / `clogit`)
            via log-space Krailo-Pike / Howard forward-backward DP and exact
            directional tangent Hessian + Newton-Raphson + OIM VCE.
  - Mode 2: Adaptive Gauss-Hermite Quadrature `xtprobit, re` with Cody (1969)
            IEEE-754 `erfc` / `norm_cdf` / `log_norm_cdf`.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SEEK_END,
    SYS_CLOSE,
    SYS_LSEEK,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_literal,
)

MAGIC_U64 = struct.unpack("<Q", b"XTLOGT01")[0]
HDR_BYTES = 64

STATE_SIZE = 768
STATE = 28

S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N = 16
S_K = 24
S_G = 32
S_Q = 40
S_MODE = 48
S_MAX_ITER = 56
S_TOL = 64
S_DIM = 72
S_MAX_T = 80

S_IN_X = 88
S_IN_Y = 96
S_IN_OFFSETS = 104
S_IN_TIMES = 112

S_WS_PTR = 120
S_WS_SIZE = 128

# Workspace pointers (relocated by adding S_WS_PTR)
S_NODES = 136
S_LOG_PW = 144
S_U_MODES = 152
S_TMP_MODES = 160
S_XB_ALL = 168
S_LOG_TERMS = 176
S_GRAD_BETA_Q = 184
S_GRAD_PSI_Q = 192
S_GRAD_PAIR = 200

S_THETA = 208
S_CAND = 216
S_GRAD = 224
S_NEXT_GRAD = 232
S_DIR = 240
S_S_VEC = 248
S_Y_VEC = 256
S_HY = 264
S_TP = 272
S_TM = 280
S_GP = 288
S_GM = 296
S_B_POOL = 304
S_G_POOL = 312
S_STEP_P = 320
S_CAND_P = 328

S_H_POOL = 336
S_VCE_POOL = 344
S_INV_H = 352
S_NEG_HESS = 360
S_VCE = 368
S_AUG = 376
S_LIN_MAT = 384
S_LIN_RHS = 392

# FE workspace pointers
S_FE_ETA = 400
S_FE_FDP = 408
S_FE_BDP = 416
S_FE_LT = 424
S_FE_PT = 432
S_FE_DF = 440
S_FE_DB = 448
S_FE_SC_I = 456
S_FE_HS_I = 464

WS_SLOT_FIRST = S_NODES
WS_SLOT_LAST = S_FE_HS_I

# Scalars
S_LL = 480
S_LL_POOLED = 488
S_ITERS = 496
S_CONVERGED = 504
S_N_USED = 512
S_G_USED = 520
S_TICKS_TOTAL = 528
S_CNTFRQ = 536
S_SIG_E2 = 544
S_SLOPE = 552
S_NEXT_LL = 560
S_LL_NULL = 568
S_TICKS_START = 576


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_reserve(asm: Arm64Asm, size_reg: int, slot_off: int) -> None:
    _st_s(asm, 21, slot_off)
    asm.add(21, 21, size_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(9, 15)
    asm.and_reg(21, 21, 9)


def _emit_rodata_constants(asm: Arm64Asm) -> None:
    asm.add_f64_const("k_zero", 0.0)
    asm.add_f64_const("k_one", 1.0)
    asm.add_f64_const("k_two", 2.0)
    asm.add_f64_const("k_half", 0.5)
    asm.add_f64_const("k_neg_inf", float("-inf"))
    asm.add_f64_const("k_pi", math.pi)
    asm.add_f64_const("k_sqrt2", math.sqrt(2.0))
    asm.add_f64_const("k_pim4", math.pi**-0.25)
    asm.add_f64_const("k_log_inv_sqrt_pi", -0.5 * math.log(math.pi))
    asm.add_f64_const("k_inv_sqrt_2pi", 1.0 / math.sqrt(2.0 * math.pi))
    asm.add_f64_const("k_log_2pi", math.log(2.0 * math.pi))
    asm.add_f64_const("k_inv_sqrt_pi", 1.0 / math.sqrt(math.pi))
    asm.add_f64_const("k_sig_e2_logit", math.pi * math.pi / 3.0)

    asm.add_f64_const("k_armijo", 1e-4)
    asm.add_f64_const("k_eps_ll", 1e-12)
    asm.add_f64_const("k_tol_pool", 1e-10)
    asm.add_f64_const("k_tol_step_pool", 1e-12)
    asm.add_f64_const("k_tol_bfgs", 1e-14)
    asm.add_f64_const("k_tol_step_scale", 1e-2)
    asm.add_f64_const("k_piv_eps", 1e-14)
    asm.add_f64_const("k_ridge", 1e-8)
    asm.add_f64_const("k_hc_eps", 1e-6)
    asm.add_f64_const("k_005", 0.05)
    asm.add_f64_const("k_01", 0.1)
    asm.add_f64_const("k_psi_lo", -12.0)
    asm.add_f64_const("k_psi_hi", 5.0)
    asm.add_f64_const("k_psi_clamp_lo", -14.0)
    asm.add_f64_const("k_psi_clamp_hi", 6.0)
    asm.add_f64_const("k_alpha_min", 1e-12)
    asm.add_f64_const("k_alpha_min_pol", 1e-8)
    asm.add_f64_const("k_1e15", 1e-15)
    asm.add_f64_const("k_1e12", 1e-12)
    asm.add_f64_const("k_1e300", 1e-300)
    asm.add_f64_const("k_35", 35.0)
    asm.add_f64_const("k_m35", -35.0)
    asm.add_f64_const("k_8", 8.0)
    asm.add_f64_const("k_m8", -8.0)
    asm.add_f64_const("k_m5", -5.0)
    asm.add_f64_const("k_3", 3.0)
    asm.add_f64_const("k_15", 15.0)

    asm.add_f64_const("k_gh_c1", 1.85575)
    asm.add_f64_const("k_gh_p1", -1.0 / 6.0)
    asm.add_f64_const("k_gh_c2", 1.14)
    asm.add_f64_const("k_gh_p2", 0.426)
    asm.add_f64_const("k_gh_186", 1.86)
    asm.add_f64_const("k_gh_086", 0.86)
    asm.add_f64_const("k_gh_191", 1.91)
    asm.add_f64_const("k_gh_091", 0.91)

    for i, sv in enumerate((0.25, 0.6, 1.1, 1.7)):
        asm.add_f64_const(f"k_grid_{i}", sv)

    asm.add_f64_const("k_erfc_t1", 0.46875)
    asm.add_f64_const("k_erfc_t2", 4.0)
    asm.add_f64_const("k_erfc_t3", 27.0)
    for i, v in enumerate((
        3.16112374387056560e0,
        1.13864154151050156e2,
        3.77485237685302021e2,
        3.20937758913846947e3,
        1.85777706184603153e-1,
    )):
        asm.add_f64_const(f"k_ep1_{i}", v)
    for i, v in enumerate((
        2.36012909523441209e1,
        2.44024637934444173e2,
        1.28261652607737228e3,
        2.84423683343917062e3,
    )):
        asm.add_f64_const(f"k_eq1_{i}", v)
    for i, v in enumerate((
        5.64188496988670089e-1,
        8.88314979438837594e0,
        6.61191906371416295e1,
        2.98635138197400131e2,
        8.81952221241769090e2,
        1.71204761263407058e3,
        2.05107837782607147e3,
        1.23033935479799725e3,
        2.15311535474403846e-8,
    )):
        asm.add_f64_const(f"k_ep2_{i}", v)
    for i, v in enumerate((
        1.57449261107098347e1,
        1.17693950891312499e2,
        5.37181101862009858e2,
        1.62138957456669019e3,
        3.29079923573345963e3,
        4.36261909014324716e3,
        3.43936767414372164e3,
        1.23033935480374942e3,
    )):
        asm.add_f64_const(f"k_eq2_{i}", v)
    for i, v in enumerate((
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        1.63153871373020978e-2,
    )):
        asm.add_f64_const(f"k_ep3_{i}", v)
    for i, v in enumerate((
        2.56852019228982231e0,
        1.87295284992346047e0,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    )):
        asm.add_f64_const(f"k_eq3_{i}", v)

    asm.add_f64x2_const("v_zero", 0.0, 0.0)
    asm.add_f64x2_const("v_one", 1.0, 1.0)
    asm.add_f64x2_const("v_two", 2.0, 2.0)
    asm.add_f64x2_const("v_half", 0.5, 0.5)
    asm.add_f64x2_const("v_sqrt2", math.sqrt(2.0), math.sqrt(2.0))

    asm.add_f64x2_const("v_exp_lo", -708.0)
    asm.add_f64x2_const("v_exp_hi", 708.0)
    asm.add_f64x2_const("v_inv_ln2", 1.44269504088896340736)
    asm.add_f64x2_const("v_ln2_hi", 0.693147180369123816490)
    asm.add_f64x2_const("v_ln2_lo", 1.90821492927058770002e-10)
    asm.add_u64x2_const("v_exp_bias", 1023)
    for name, val in (
        ("v_ec12", 1.0 / 479001600.0),
        ("v_ec11", 1.0 / 39916800.0),
        ("v_ec10", 1.0 / 3628800.0),
        ("v_ec9", 1.0 / 362880.0),
        ("v_ec8", 1.0 / 40320.0),
        ("v_ec7", 1.0 / 5040.0),
        ("v_ec6", 1.0 / 720.0),
        ("v_ec5", 1.0 / 120.0),
        ("v_ec4", 1.0 / 24.0),
        ("v_ec3", 1.0 / 6.0),
        ("v_ec2", 0.5),
    ):
        asm.add_f64x2_const(name, val)

    asm.add_u64x2_const("v_log_magic", 0x00095F619980C433)
    for d in (19, 17, 15, 13, 11, 9, 7, 5, 3):
        asm.add_f64x2_const(f"v_lc{d}", 1.0 / float(d))


def _emit_exp_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 exp(V0.2D) -> V0.2D (< 5e-16 rel err)."""
    asm.label("_exp_2d")
    asm.ldr_q_lit(16, "v_exp_lo")
    asm.fcmgt_2d(17, 0, 16)
    asm.fmax_2d(0, 0, 16)
    asm.ldr_q_lit(18, "v_exp_hi")
    asm.fmin_2d(0, 0, 18)

    asm.ldr_q_lit(19, "v_inv_ln2")
    asm.fmul_2d(1, 0, 19)
    asm.frintn_2d(1, 1)

    asm.orr_v16b(2, 0, 0)
    asm.ldr_q_lit(19, "v_ln2_hi")
    asm.fmls_2d(2, 1, 19)
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.fmls_2d(2, 1, 19)

    asm.ldr_q_lit(3, "v_ec12")
    cur = 3
    for cname in (
        "v_ec11",
        "v_ec10",
        "v_ec9",
        "v_ec8",
        "v_ec7",
        "v_ec6",
        "v_ec5",
        "v_ec4",
        "v_ec3",
        "v_ec2",
        "v_one",
        "v_one",
    ):
        nxt = 4 if cur == 3 else 3
        asm.ldr_q_lit(nxt, cname)
        asm.fmla_2d(nxt, 2, cur)
        cur = nxt

    asm.fcvtns_2d(5, 1)
    asm.ldr_q_lit(6, "v_exp_bias")
    asm.add_2d(5, 5, 6)
    asm.shl_2d(5, 5, 52)
    asm.fmul_2d(0, cur, 5)
    asm.and_v16b(0, 0, 17)
    asm.ret()


def _emit_log_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 log(V0.2D) -> V0.2D (< 3e-16 rel err)."""
    asm.label("_log_2d")
    asm.ldr_q_lit(1, "v_log_magic")
    asm.add_2d(2, 0, 1)
    asm.sshr_2d(2, 2, 52)
    asm.ldr_q_lit(3, "v_exp_bias")
    asm.sub_2d(2, 2, 3)
    asm.shl_2d(4, 2, 52)
    asm.sub_2d(5, 0, 4)

    asm.ldr_q_lit(6, "v_one")
    asm.fsub_2d(16, 5, 6)
    asm.fadd_2d(17, 5, 6)
    asm.fdiv_2d(16, 16, 17)
    asm.fmul_2d(17, 16, 16)

    asm.ldr_q_lit(3, "v_lc19")
    cur = 3
    for cname in (
        "v_lc17",
        "v_lc15",
        "v_lc13",
        "v_lc11",
        "v_lc9",
        "v_lc7",
        "v_lc5",
        "v_lc3",
        "v_one",
    ):
        nxt = 4 if cur == 3 else 3
        asm.ldr_q_lit(nxt, cname)
        asm.fmla_2d(nxt, 17, cur)
        cur = nxt

    asm.ldr_q_lit(18, "v_two")
    asm.fmul_2d(16, 16, 18)
    asm.fmul_2d(16, 16, cur)

    asm.scvtf_2d(2, 2)
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.fmla_2d(16, 2, 19)
    asm.ldr_q_lit(20, "v_ln2_hi")
    asm.fmla_2d(16, 2, 20)
    asm.orr_v16b(0, 16, 16)
    asm.ret()


def _emit_scalar_math_helpers(asm: Arm64Asm) -> None:
    asm.label("_exp_d")
    asm.dup_2d_elem0(0, 0)
    asm.b("_exp_2d")

    asm.label("_log_d")
    asm.dup_2d_elem0(0, 0)
    asm.b("_log_2d")

    asm.label("_log_add_exp_d")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.ldr_d_lit(2, "k_neg_inf")
    asm.fcmp_d(0, 2)
    asm.b_cond("ne", "_lae_chk_b")
    asm.fmov_d(0, 1)
    asm.b("_lae_done")
    asm.label("_lae_chk_b")
    asm.fcmp_d(1, 2)
    asm.b_cond("eq", "_lae_done")
    asm.fmax_d(8, 0, 1)
    asm.fsub_d(0, 0, 1)
    asm.fabs_d(0, 0)
    asm.fneg_d(0, 0)
    asm.bl("_exp_d")
    asm.ldr_d_lit(1, "k_one")
    asm.fadd_d(0, 0, 1)
    asm.bl("_log_d")
    asm.fadd_d(0, 8, 0)
    asm.label("_lae_done")
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_dot_neon")
    asm.movi_2d_zero(0)
    asm.lsr_imm(3, 2, 1)
    asm.cbz(3, "_dn_tail")
    asm.label("_dn_loop")
    asm.ldr_q(1, 0, 0)
    asm.ldr_q(2, 1, 0)
    asm.fmla_2d(0, 1, 2)
    asm.add_imm(0, 0, 16)
    asm.add_imm(1, 1, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_dn_loop")
    asm.label("_dn_tail")
    asm.faddp_d(0, 0)
    asm.movz(4, 1)
    asm.and_reg(4, 2, 4)
    asm.cbz(4, "_dn_done")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.fmadd_d(0, 1, 2, 0)
    asm.label("_dn_done")
    asm.ret()

    # _max_abs_vec: X0 = ptr, X1 = n -> D0 = max |v[i]| (propagates NaN)
    asm.label("_max_abs_vec")
    asm.ldr_d_lit(0, "k_zero")
    asm.movz(9, 0)
    asm.label("_mav_loop")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_mav_done")
    asm.ldr_d_reg_lsl3(1, 0, 9)
    asm.fcmp_d(1, 1)
    asm.b_cond("vs", "_mav_nan")
    asm.fabs_d(1, 1)
    asm.fmax_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.b("_mav_loop")
    asm.label("_mav_nan")
    asm.fmov_d(0, 1)
    asm.label("_mav_done")
    asm.ret()

    # _erfc_d: D0 = x -> D0 = erfc(x)
    asm.label("_erfc_d")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_erfc_nonneg")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label("_erfc_nonneg")
    asm.ldr_d_lit(1, "k_erfc_t3")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_erfc_le27")
    asm.ldr_d_lit(0, "k_zero")
    asm.b("_erfc_sign_adj")

    asm.label("_erfc_le27")
    asm.ldr_d_lit(1, "k_erfc_t1")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_erfc_reg2_chk")
    asm.fmul_d(2, 0, 0)
    asm.ldr_d_lit(3, "k_ep1_4")
    for i in range(4):
        asm.ldr_d_lit(4, f"k_ep1_{i}")
        asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_eq1_0")
    asm.fadd_d(4, 2, 4)
    for i in range(1, 4):
        asm.ldr_d_lit(5, f"k_eq1_{i}")
        asm.fmadd_d(4, 4, 2, 5)
    asm.fdiv_d(3, 3, 4)
    asm.ldr_d_lit(4, "k_one")
    asm.fmsub_d(0, 0, 3, 4)
    asm.b("_erfc_sign_adj")

    asm.label("_erfc_reg2_chk")
    asm.ldr_d_lit(1, "k_erfc_t2")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_erfc_reg3")
    asm.ldr_d_lit(3, "k_ep2_8")
    for i in range(8):
        asm.ldr_d_lit(4, f"k_ep2_{i}")
        asm.fmadd_d(3, 3, 0, 4)
    asm.ldr_d_lit(4, "k_eq2_0")
    asm.fadd_d(4, 0, 4)
    for i in range(1, 8):
        asm.ldr_d_lit(5, f"k_eq2_{i}")
        asm.fmadd_d(4, 4, 0, 5)
    asm.fdiv_d(8, 3, 4)
    asm.fmul_d(0, 0, 0)
    asm.fneg_d(0, 0)
    asm.stp_pre(9, 10, SP, -16)
    asm.bl("_exp_d")
    asm.ldp_post(9, 10, SP, 16)
    asm.fmul_d(0, 0, 8)
    asm.b("_erfc_sign_adj")

    asm.label("_erfc_reg3")
    asm.fmov_d(9, 0)
    asm.fmul_d(2, 0, 0)
    asm.ldr_d_lit(3, "k_one")
    asm.fdiv_d(2, 3, 2)
    asm.ldr_d_lit(3, "k_ep3_5")
    for i in range(5):
        asm.ldr_d_lit(4, f"k_ep3_{i}")
        asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_eq3_0")
    asm.fadd_d(4, 2, 4)
    for i in range(1, 5):
        asm.ldr_d_lit(5, f"k_eq3_{i}")
        asm.fmadd_d(4, 4, 2, 5)
    asm.fdiv_d(3, 3, 4)
    asm.ldr_d_lit(4, "k_inv_sqrt_pi")
    asm.fmadd_d(3, 2, 3, 4)
    asm.fdiv_d(8, 3, 9)
    asm.fmul_d(0, 9, 9)
    asm.fneg_d(0, 0)
    asm.stp_pre(9, 10, SP, -16)
    asm.bl("_exp_d")
    asm.ldp_post(9, 10, SP, 16)
    asm.fmul_d(0, 0, 8)

    asm.label("_erfc_sign_adj")
    asm.cbz(9, "_erfc_done")
    asm.ldr_d_lit(1, "k_two")
    asm.fsub_d(0, 1, 0)
    asm.label("_erfc_done")
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_norm_cdf_d")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.fmov_d(8, 0)
    asm.fabs_d(0, 0)
    asm.ldr_d_lit(1, "k_sqrt2")
    asm.fdiv_d(0, 0, 1)
    asm.bl("_erfc_d")
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(0, 0, 1)
    asm.fcmp_d_zero(8)
    asm.b_cond("lt", "_ncdf_done")
    asm.ldr_d_lit(1, "k_one")
    asm.fsub_d(0, 1, 0)
    asm.label("_ncdf_done")
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_log_norm_cdf_d")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.fmov_d(8, 0)
    asm.ldr_d_lit(1, "k_m5")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_lncdf_tail")
    asm.bl("_norm_cdf_d")
    asm.ldr_d_lit(1, "k_1e300")
    asm.fmax_d(0, 0, 1)
    asm.bl("_log_d")
    asm.b("_lncdf_done")
    asm.label("_lncdf_tail")
    asm.fmul_d(1, 8, 8)
    asm.ldr_d_lit(2, "k_one")
    asm.fdiv_d(9, 2, 1)
    asm.ldr_d_lit(3, "k_15")
    asm.ldr_d_lit(4, "k_3")
    asm.fmsub_d(3, 9, 3, 4)
    asm.fmsub_d(3, 9, 3, 2)
    asm.fmsub_d(0, 9, 3, 2)
    asm.ldr_d_lit(1, "k_1e12")
    asm.fmax_d(0, 0, 1)
    asm.bl("_log_d")
    asm.fmov_d(9, 0)
    asm.fneg_d(0, 8)
    asm.bl("_log_d")
    asm.fsub_d(9, 9, 0)
    asm.fmul_d(1, 8, 8)
    asm.ldr_d_lit(2, "k_half")
    asm.ldr_d_lit(3, "k_log_2pi")
    asm.fadd_d(1, 1, 3)
    asm.fmul_d(1, 1, 2)
    asm.fsub_d(0, 9, 1)
    asm.label("_lncdf_done")
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _link_eval_d: D0 = y, D1 = eta, X0 = mode -> D0=ll, D1=gi, D2=hi
    asm.label("_link_eval_d")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.stp_d_pre(10, 11, SP, -16)
    asm.fmov_d(8, 0)
    asm.fmov_d(9, 1)
    asm.cmp_imm(0, 2)
    asm.b_cond("eq", "_le_probit")

    asm.fabs_d(0, 9)
    asm.fneg_d(0, 0)
    asm.bl("_exp_d")
    asm.fmov_d(10, 0)
    asm.ldr_d_lit(1, "k_one")
    asm.fadd_d(11, 1, 10)
    asm.fmov_d(0, 11)
    asm.bl("_log_d")
    asm.ldr_d_lit(1, "k_zero")
    asm.fmax_d(1, 9, 1)
    asm.fadd_d(0, 0, 1)
    asm.fmsub_d(0, 8, 9, 0)
    asm.fneg_d(0, 0)
    asm.ldr_d_lit(1, "k_one")
    asm.fcmp_d_zero(9)
    asm.fcsel_d(2, 1, 10, "ge")
    asm.fdiv_d(2, 2, 11)
    asm.fsub_d(1, 8, 2)
    asm.ldr_d_lit(3, "k_one")
    asm.fsub_d(3, 3, 2)
    asm.fmul_d(2, 2, 3)
    asm.b("_le_done")

    asm.label("_le_probit")
    asm.ldr_d_lit(1, "k_m35")
    asm.fmax_d(9, 9, 1)
    asm.ldr_d_lit(1, "k_35")
    asm.fmin_d(9, 9, 1)
    asm.fmov_d(0, 9)
    asm.bl("_log_norm_cdf_d")
    asm.fmov_d(10, 0)
    asm.fneg_d(0, 9)
    asm.bl("_log_norm_cdf_d")
    asm.fmov_d(11, 0)
    asm.ldr_d_lit(1, "k_one")
    asm.fsub_d(2, 1, 8)
    asm.fmul_d(0, 8, 10)
    asm.fmadd_d(10, 2, 11, 0)

    asm.fmul_d(0, 9, 9)
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(0, 0, 1)
    asm.fneg_d(0, 0)
    asm.bl("_exp_d")
    asm.ldr_d_lit(1, "k_inv_sqrt_2pi")
    asm.fmul_d(11, 0, 1)

    asm.ldr_d_lit(1, "k_m8")
    asm.fcmp_d(9, 1)
    asm.b_cond("le", "_lep_r1_asym")
    asm.fmov_d(0, 9)
    asm.bl("_norm_cdf_d")
    asm.ldr_d_lit(1, "k_1e300")
    asm.fmax_d(0, 0, 1)
    asm.fdiv_d(0, 11, 0)
    asm.b("_lep_r1_done")
    asm.label("_lep_r1_asym")
    asm.fneg_d(1, 9)
    asm.ldr_d_lit(2, "k_one")
    asm.fdiv_d(3, 2, 1)
    asm.ldr_d_lit(4, "k_two")
    asm.fmul_d(5, 3, 3)
    asm.fmul_d(5, 5, 3)
    asm.fadd_d(0, 1, 3)
    asm.fmsub_d(0, 4, 5, 0)
    asm.label("_lep_r1_done")
    asm.stp_d_pre(10, 0, SP, -16)

    asm.ldr_d_lit(1, "k_8")
    asm.fcmp_d(9, 1)
    asm.b_cond("ge", "_lep_r0_asym")
    asm.fneg_d(0, 9)
    asm.bl("_norm_cdf_d")
    asm.ldr_d_lit(1, "k_1e300")
    asm.fmax_d(0, 0, 1)
    asm.fdiv_d(3, 11, 0)
    asm.b("_lep_r0_done")
    asm.label("_lep_r0_asym")
    asm.ldr_d_lit(2, "k_one")
    asm.fdiv_d(3, 2, 9)
    asm.ldr_d_lit(4, "k_two")
    asm.fmul_d(5, 3, 3)
    asm.fmul_d(5, 5, 3)
    asm.fadd_d(1, 9, 3)
    asm.fmsub_d(3, 4, 5, 1)
    asm.label("_lep_r0_done")
    asm.ldp_d_post(10, 4, SP, 16)

    asm.ldr_d_lit(5, "k_one")
    asm.fsub_d(5, 5, 8)
    asm.fmul_d(1, 8, 4)
    asm.fmsub_d(1, 5, 3, 1)

    asm.fadd_d(6, 4, 9)
    asm.fmul_d(6, 4, 6)
    asm.fmul_d(6, 8, 6)
    asm.fsub_d(7, 3, 9)
    asm.fmul_d(7, 3, 7)
    asm.fmadd_d(2, 5, 7, 6)
    asm.ldr_d_lit(6, "k_1e15")
    asm.fmax_d(2, 2, 6)
    asm.fmov_d(0, 10)

    asm.label("_le_done")
    asm.ldp_d_post(10, 11, SP, 16)
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_zero_f64_buf(asm: Arm64Asm, ptr_reg: int, count_reg: int, tag: str) -> None:
    """Zero `count_reg` f64 entries at `ptr_reg` using NEON 2D stores. Clobbers x2-x4, v0."""
    assert ptr_reg not in (2, 3, 4) and count_reg not in (2, 3, 4)
    asm.movi_2d_zero(0)
    asm.mov(2, ptr_reg)
    asm.lsr_imm(3, count_reg, 1)
    asm.cbz(3, f"_zf_tail_{tag}")
    asm.label(f"_zf_loop_{tag}")
    asm.str_q(0, 2, 0)
    asm.add_imm(2, 2, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", f"_zf_loop_{tag}")
    asm.label(f"_zf_tail_{tag}")
    asm.movz(4, 1)
    asm.and_reg(4, count_reg, 4)
    asm.cbz(4, f"_zf_done_{tag}")
    asm.str_d(0, 2, 0)
    asm.label(f"_zf_done_{tag}")


def _emit_linear_algebra(asm: Arm64Asm) -> None:
    asm.label("_solve_linear")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 2)
    asm.mov(20, 3)
    _ld_s(asm, 21, S_LIN_MAT)
    _ld_s(asm, 22, S_LIN_RHS)

    asm.mul(9, 19, 19)
    asm.movz(10, 0)
    asm.label("_sl_cpy_a")
    asm.cmp(10, 9)
    asm.b_cond("hs", "_sl_cpy_b_init")
    asm.ldr_d_reg_lsl3(0, 0, 10)
    asm.str_d_reg_lsl3(0, 21, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_sl_cpy_a")

    asm.label("_sl_cpy_b_init")
    asm.movz(10, 0)
    asm.label("_sl_cpy_b")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_sl_elim_init")
    asm.ldr_d_reg_lsl3(0, 1, 10)
    asm.str_d_reg_lsl3(0, 22, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_sl_cpy_b")

    asm.label("_sl_elim_init")
    asm.movz(23, 0)
    asm.label("_sl_col_loop")
    asm.cmp(23, 19)
    asm.b_cond("hs", "_sl_back_init")

    asm.mov(24, 23)
    asm.mul(9, 23, 19)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_sl_piv_fail")
    asm.fabs_d(0, 0)
    asm.add_imm(10, 23, 1)
    asm.label("_sl_piv_scan")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_sl_piv_chk")
    asm.mul(9, 10, 19)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(1, 21, 9)
    asm.fcmp_d(1, 1)
    asm.b_cond("vs", "_sl_piv_fail")
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("ls", "_sl_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(24, 10)
    asm.label("_sl_piv_next")
    asm.add_imm(10, 10, 1)
    asm.b("_sl_piv_scan")

    asm.label("_sl_piv_chk")
    asm.ldr_d_lit(1, "k_piv_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_sl_piv_ok")
    asm.label("_sl_piv_fail")
    asm.movn(0, 0)
    asm.b("_sl_ret")

    asm.label("_sl_piv_ok")
    asm.cmp(24, 23)
    asm.b_cond("eq", "_sl_no_swap")
    asm.mov(10, 23)
    asm.label("_sl_swap_k")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_sl_swap_rhs")
    asm.mul(9, 23, 19)
    asm.add(9, 9, 10)
    asm.mul(11, 24, 19)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.ldr_d_reg_lsl3(1, 21, 11)
    asm.str_d_reg_lsl3(1, 21, 9)
    asm.str_d_reg_lsl3(0, 21, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_sl_swap_k")
    asm.label("_sl_swap_rhs")
    asm.ldr_d_reg_lsl3(0, 22, 23)
    asm.ldr_d_reg_lsl3(1, 22, 24)
    asm.str_d_reg_lsl3(1, 22, 23)
    asm.str_d_reg_lsl3(0, 22, 24)

    asm.label("_sl_no_swap")
    asm.mul(9, 23, 19)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.ldr_d_lit(1, "k_one")
    asm.fdiv_d(2, 1, 0)

    asm.add_imm(10, 23, 1)
    asm.label("_sl_elim_row")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_sl_col_next")
    asm.mul(11, 10, 19)
    asm.add(12, 11, 23)
    asm.ldr_d_reg_lsl3(3, 21, 12)
    asm.fmul_d(3, 3, 2)
    asm.ldr_d_lit(4, "k_zero")
    asm.str_d_reg_lsl3(4, 21, 12)
    asm.add_imm(13, 23, 1)
    asm.mul(14, 23, 19)
    asm.label("_sl_elim_k")
    asm.cmp(13, 19)
    asm.b_cond("hs", "_sl_elim_rhs")
    asm.add(15, 11, 13)
    asm.add(16, 14, 13)
    asm.ldr_d_reg_lsl3(4, 21, 15)
    asm.ldr_d_reg_lsl3(5, 21, 16)
    asm.fmsub_d(4, 3, 5, 4)
    asm.str_d_reg_lsl3(4, 21, 15)
    asm.add_imm(13, 13, 1)
    asm.b("_sl_elim_k")
    asm.label("_sl_elim_rhs")
    asm.ldr_d_reg_lsl3(4, 22, 10)
    asm.ldr_d_reg_lsl3(5, 22, 23)
    asm.fmsub_d(4, 3, 5, 4)
    asm.str_d_reg_lsl3(4, 22, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_sl_elim_row")

    asm.label("_sl_col_next")
    asm.add_imm(23, 23, 1)
    asm.b("_sl_col_loop")

    asm.label("_sl_back_init")
    asm.mov(23, 19)
    asm.label("_sl_back_loop")
    asm.cbz(23, "_sl_ok")
    asm.sub_imm(23, 23, 1)
    asm.ldr_d_reg_lsl3(0, 22, 23)
    asm.add_imm(10, 23, 1)
    asm.mul(11, 23, 19)
    asm.label("_sl_back_k")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_sl_back_div")
    asm.add(12, 11, 10)
    asm.ldr_d_reg_lsl3(1, 21, 12)
    asm.ldr_d_reg_lsl3(2, 20, 10)
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(10, 10, 1)
    asm.b("_sl_back_k")
    asm.label("_sl_back_div")
    asm.add(12, 11, 23)
    asm.ldr_d_reg_lsl3(1, 21, 12)
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 20, 23)
    asm.b("_sl_back_loop")

    asm.label("_sl_ok")
    asm.movz(0, 0)
    asm.label("_sl_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_invert_mat")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 1)
    asm.mov(20, 2)
    _ld_s(asm, 21, S_AUG)
    asm.lsl_imm(22, 19, 1)

    asm.mul(9, 19, 22)
    asm.stp_pre(0, 9, SP, -16)
    _emit_zero_f64_buf(asm, 21, 9, "aug")
    asm.ldp_post(0, 9, SP, 16)

    asm.movz(10, 0)
    asm.label("_im_init_r")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_im_col_init")
    asm.movz(11, 0)
    asm.mul(12, 10, 19)
    asm.mul(13, 10, 22)
    asm.label("_im_init_c")
    asm.cmp(11, 19)
    asm.b_cond("hs", "_im_init_eye")
    asm.add(14, 12, 11)
    asm.add(15, 13, 11)
    asm.ldr_d_reg_lsl3(0, 0, 14)
    asm.str_d_reg_lsl3(0, 21, 15)
    asm.add_imm(11, 11, 1)
    asm.b("_im_init_c")
    asm.label("_im_init_eye")
    asm.add(15, 13, 19)
    asm.add(15, 15, 10)
    asm.ldr_d_lit(0, "k_one")
    asm.str_d_reg_lsl3(0, 21, 15)
    asm.add_imm(10, 10, 1)
    asm.b("_im_init_r")

    asm.label("_im_col_init")
    asm.movz(23, 0)
    asm.label("_im_col_loop")
    asm.cmp(23, 19)
    asm.b_cond("hs", "_im_copy_out")
    asm.mov(24, 23)
    asm.mul(9, 23, 22)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_im_piv_fail")
    asm.fabs_d(0, 0)
    asm.add_imm(10, 23, 1)
    asm.label("_im_piv_scan")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_im_piv_chk")
    asm.mul(9, 10, 22)
    asm.add(9, 9, 23)
    asm.ldr_d_reg_lsl3(1, 21, 9)
    asm.fcmp_d(1, 1)
    asm.b_cond("vs", "_im_piv_fail")
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("ls", "_im_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(24, 10)
    asm.label("_im_piv_next")
    asm.add_imm(10, 10, 1)
    asm.b("_im_piv_scan")

    asm.label("_im_piv_chk")
    asm.ldr_d_lit(1, "k_piv_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_im_piv_ok")
    asm.label("_im_piv_fail")
    asm.movn(0, 0)
    asm.b("_im_ret")

    asm.label("_im_piv_ok")
    asm.cmp(24, 23)
    asm.b_cond("eq", "_im_no_swap")
    asm.mul(9, 23, 22)
    asm.mul(11, 24, 22)
    asm.movz(10, 0)
    asm.label("_im_swap_k")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_im_no_swap")
    asm.add(12, 9, 10)
    asm.add(13, 11, 10)
    asm.ldr_d_reg_lsl3(0, 21, 12)
    asm.ldr_d_reg_lsl3(1, 21, 13)
    asm.str_d_reg_lsl3(1, 21, 12)
    asm.str_d_reg_lsl3(0, 21, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_im_swap_k")

    asm.label("_im_no_swap")
    asm.mul(9, 23, 22)
    asm.add(12, 9, 23)
    asm.ldr_d_reg_lsl3(0, 21, 12)
    asm.ldr_d_lit(1, "k_one")
    asm.fdiv_d(2, 1, 0)
    asm.movz(10, 0)
    asm.label("_im_scale_k")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_im_elim_init")
    asm.add(12, 9, 10)
    asm.ldr_d_reg_lsl3(0, 21, 12)
    asm.fmul_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 21, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_im_scale_k")

    asm.label("_im_elim_init")
    asm.movz(10, 0)
    asm.label("_im_elim_row")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_im_col_next")
    asm.cmp(10, 23)
    asm.b_cond("eq", "_im_elim_next")
    asm.mul(11, 10, 22)
    asm.add(12, 11, 23)
    asm.ldr_d_reg_lsl3(3, 21, 12)
    asm.movz(13, 0)
    asm.label("_im_elim_k")
    asm.cmp(13, 22)
    asm.b_cond("hs", "_im_elim_next")
    asm.add(14, 11, 13)
    asm.add(15, 9, 13)
    asm.ldr_d_reg_lsl3(0, 21, 14)
    asm.ldr_d_reg_lsl3(1, 21, 15)
    asm.fmsub_d(0, 3, 1, 0)
    asm.str_d_reg_lsl3(0, 21, 14)
    asm.add_imm(13, 13, 1)
    asm.b("_im_elim_k")
    asm.label("_im_elim_next")
    asm.add_imm(10, 10, 1)
    asm.b("_im_elim_row")

    asm.label("_im_col_next")
    asm.add_imm(23, 23, 1)
    asm.b("_im_col_loop")

    asm.label("_im_copy_out")
    asm.movz(10, 0)
    asm.label("_im_co_r")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_im_ok")
    asm.mul(11, 10, 22)
    asm.add(11, 11, 19)
    asm.mul(12, 10, 19)
    asm.movz(13, 0)
    asm.label("_im_co_c")
    asm.cmp(13, 19)
    asm.b_cond("hs", "_im_co_r_next")
    asm.add(14, 11, 13)
    asm.add(15, 12, 13)
    asm.ldr_d_reg_lsl3(0, 21, 14)
    asm.str_d_reg_lsl3(0, 20, 15)
    asm.add_imm(13, 13, 1)
    asm.b("_im_co_c")
    asm.label("_im_co_r_next")
    asm.add_imm(10, 10, 1)
    asm.b("_im_co_r")

    asm.label("_im_ok")
    asm.movz(0, 0)
    asm.label("_im_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_stage0_open_and_alloc(asm: Arm64Asm) -> None:
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.sub_imm(SP, SP, STATE_SIZE)
    asm.mov(STATE, SP)
    asm.ldr(19, 1, 8)

    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)

    asm.label("_open_ok")
    asm.mov(20, 0)

    asm.mov(0, 20)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    asm.b_cond("cc", "_lseek_ok")
    emit_exit(asm, 2)

    asm.label("_lseek_ok")
    asm.cmp_imm(0, HDR_BYTES)
    asm.b_cond("hs", "_size_hdr_ok")
    emit_exit(asm, 3)

    asm.label("_size_hdr_ok")
    asm.mov(21, 0)
    _st_s(asm, 21, S_FILE_SIZE)

    asm.movz(0, 0)
    asm.mov(1, 21)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_in_ok")
    emit_exit(asm, 3)

    asm.label("_mmap_in_ok")
    asm.mov(25, 0)
    _st_s(asm, 25, S_FILE_PTR)

    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.ldr(0, 25, 0)
    asm.mov_imm64(1, MAGIC_U64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    asm.ldr(19, 25, 8)
    asm.ldr(20, 25, 16)
    asm.ldr(22, 25, 24)
    asm.ldr(23, 25, 32)
    asm.ldr(24, 25, 40)
    asm.ldr(26, 25, 48)
    asm.ldr_d(0, 25, 56)

    asm.cbnz(19, "_n_ok")
    emit_exit(asm, 4)
    asm.label("_n_ok")
    asm.cbnz(20, "_k_ok")
    emit_exit(asm, 4)
    asm.label("_k_ok")
    asm.cbnz(22, "_g_ok")
    emit_exit(asm, 4)
    asm.label("_g_ok")
    asm.cbnz(23, "_q_ok")
    emit_exit(asm, 4)
    asm.label("_q_ok")
    asm.cmp_imm(24, 2)
    asm.b_cond("ls", "_mode_ok")
    emit_exit(asm, 4)
    asm.label("_mode_ok")

    asm.mul(1, 19, 20)
    asm.lsl_imm(1, 1, 3)
    asm.lsl_imm(2, 19, 3)
    asm.add(1, 1, 2)
    asm.add_imm(2, 22, 1)
    asm.lsl_imm(2, 2, 3)
    asm.add(1, 1, 2)
    asm.lsl_imm(2, 19, 2)
    asm.add(1, 1, 2)
    asm.add_imm(1, 1, HDR_BYTES)
    asm.cmp(21, 1)
    asm.b_cond("hs", "_fsize_ok")
    emit_exit(asm, 4)

    asm.label("_fsize_ok")
    asm.cbnz(26, "_mi_ok")
    emit_exit(asm, 4)
    asm.label("_mi_ok")
    asm.fsub_d(3, 0, 0)
    asm.fcmp_d_zero(3)
    asm.b_cond("eq", "_tol_fin")
    emit_exit(asm, 4)
    asm.label("_tol_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_tol_ok")
    emit_exit(asm, 4)
    asm.label("_tol_ok")
    _st_s(asm, 19, S_N)
    _st_s(asm, 20, S_K)
    _st_s(asm, 22, S_G)
    _st_s(asm, 23, S_Q)
    _st_s(asm, 24, S_MODE)
    _st_s(asm, 26, S_MAX_ITER)
    _st_sd(asm, 0, S_TOL)
    asm.add_imm(27, 20, 1)
    _st_s(asm, 27, S_DIM)

    asm.add_imm(0, 25, HDR_BYTES)
    _st_s(asm, 0, S_IN_X)
    asm.mul(1, 19, 20)
    asm.add(0, 0, 1, shift_lsl=3)
    _st_s(asm, 0, S_IN_Y)
    asm.add(0, 0, 19, shift_lsl=3)
    _st_s(asm, 0, S_IN_OFFSETS)
    asm.add_imm(1, 22, 1)
    asm.add(0, 0, 1, shift_lsl=3)
    _st_s(asm, 0, S_IN_TIMES)

    _ld_s(asm, 9, S_IN_OFFSETS)
    asm.ldr(10, 9, 0)
    asm.cbz(10, "_off0_ok")
    emit_exit(asm, 4)
    asm.label("_off0_ok")
    asm.ldr_reg_lsl3(10, 9, 22)
    asm.cmp(10, 19)
    asm.b_cond("eq", "_offn_ok")
    emit_exit(asm, 4)
    asm.label("_offn_ok")

    asm.movz(10, 0)
    asm.movz(11, 0)
    asm.label("_maxt_loop")
    asm.cmp(11, 22)
    asm.b_cond("hs", "_maxt_done")
    asm.ldr_reg_lsl3(12, 9, 11)
    asm.add_imm(13, 11, 1)
    asm.ldr_reg_lsl3(14, 9, 13)
    asm.cmp(14, 12)
    asm.b_cond("hi", "_tlen_pos")
    emit_exit(asm, 4)
    asm.label("_tlen_pos")
    asm.sub(15, 14, 12)
    asm.cmp(15, 10)
    asm.b_cond("ls", "_maxt_next")
    asm.mov(10, 15)
    asm.label("_maxt_next")
    asm.add_imm(11, 11, 1)
    asm.b("_maxt_loop")
    asm.label("_maxt_done")
    _st_s(asm, 10, S_MAX_T)

    _ld_s(asm, 9, S_IN_Y)
    asm.ldr_d_lit(1, "k_zero")
    asm.ldr_d_lit(2, "k_one")
    asm.movz(11, 0)
    asm.label("_yval_loop")
    asm.cmp(11, 19)
    asm.b_cond("hs", "_yval_done")
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_yval_ok")
    asm.fcmp_d(0, 2)
    asm.b_cond("eq", "_yval_ok")
    emit_exit(asm, 4)
    asm.label("_yval_ok")
    asm.add_imm(11, 11, 1)
    asm.b("_yval_loop")
    asm.label("_yval_done")

    _ld_s(asm, 9, S_IN_X)
    asm.mul(12, 19, 20)
    asm.movz(11, 0)
    asm.label("_xval_loop")
    asm.cmp(11, 12)
    asm.b_cond("hs", "_xval_done")
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.fsub_d(3, 0, 0)
    asm.fcmp_d(3, 1)
    asm.b_cond("eq", "_xval_ok")
    emit_exit(asm, 4)
    asm.label("_xval_ok")
    asm.add_imm(11, 11, 1)
    asm.b("_xval_loop")
    asm.label("_xval_done")

    asm.movz(21, 0)
    asm.add_imm(10, 23, 1)
    asm.movn(11, 1)
    asm.and_reg(10, 10, 11)
    asm.lsl_imm(11, 10, 3)
    for slot in (S_NODES, S_LOG_PW, S_LOG_TERMS, S_GRAD_PSI_Q):
        _emit_reserve(asm, 11, slot)

    asm.mul(11, 10, 20)
    asm.lsl_imm(11, 11, 3)
    _emit_reserve(asm, 11, S_GRAD_BETA_Q)

    asm.lsl_imm(11, 20, 4)
    _emit_reserve(asm, 11, S_GRAD_PAIR)

    asm.lsl_imm(11, 22, 3)
    for slot in (S_U_MODES, S_TMP_MODES):
        _emit_reserve(asm, 11, slot)

    asm.lsl_imm(11, 19, 3)
    _emit_reserve(asm, 11, S_XB_ALL)

    asm.lsl_imm(11, 27, 3)
    for slot in (
        S_THETA,
        S_CAND,
        S_GRAD,
        S_NEXT_GRAD,
        S_DIR,
        S_S_VEC,
        S_Y_VEC,
        S_HY,
        S_TP,
        S_TM,
        S_GP,
        S_GM,
        S_B_POOL,
        S_G_POOL,
        S_STEP_P,
        S_CAND_P,
        S_LIN_RHS,
        S_FE_SC_I,
    ):
        _emit_reserve(asm, 11, slot)

    asm.mul(11, 27, 27)
    asm.lsl_imm(11, 11, 3)
    for slot in (S_H_POOL, S_VCE_POOL, S_INV_H, S_NEG_HESS, S_VCE, S_LIN_MAT, S_FE_HS_I):
        _emit_reserve(asm, 11, slot)

    asm.lsl_imm(11, 11, 1)
    _emit_reserve(asm, 11, S_AUG)

    _ld_s(asm, 10, S_MAX_T)
    asm.lsl_imm(11, 10, 3)
    for slot in (S_FE_ETA, S_FE_LT, S_FE_PT):
        _emit_reserve(asm, 11, slot)

    asm.add_imm(10, 10, 1)
    asm.mul(11, 10, 10)
    asm.lsl_imm(11, 11, 3)
    for slot in (S_FE_FDP, S_FE_BDP, S_FE_DF, S_FE_DB):
        _emit_reserve(asm, 11, slot)

    asm.mov_imm64(10, 0x3FFF)
    asm.add(21, 21, 10)
    asm.movn(10, 0x3FFF)
    asm.and_reg(21, 21, 10)
    _st_s(asm, 21, S_WS_SIZE)

    emit_mmap_anon(asm, 21, 22)
    _st_s(asm, 22, S_WS_PTR)

    asm.mov_imm64(9, WS_SLOT_FIRST)
    asm.mov_imm64(10, WS_SLOT_LAST)
    asm.label("_reloc_loop")
    asm.add(11, STATE, 9)
    asm.ldr(12, 11, 0)
    asm.add(12, 12, 22)
    asm.str(12, 11, 0)
    asm.add_imm(9, 9, 8)
    asm.cmp(9, 10)
    asm.b_cond("ls", "_reloc_loop")


def _emit_gauss_hermite_subroutine(asm: Arm64Asm) -> None:
    asm.label("_gauss_hermite")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.stp_d_pre(10, 11, SP, -16)

    _ld_s(asm, 19, S_Q)
    _ld_s(asm, 20, S_NODES)
    _ld_s(asm, 21, S_LOG_PW)

    asm.cmp_imm(19, 1)
    asm.b_cond("ne", "_gh_general")
    asm.ldr_d_lit(0, "k_zero")
    asm.str_d(0, 20, 0)
    asm.str_d(0, 21, 0)
    asm.b("_gh_done")

    asm.label("_gh_general")
    asm.add_imm(22, 19, 1)
    asm.lsr_imm(22, 22, 1)
    asm.movz(23, 0)
    asm.ldr_d_lit(8, "k_zero")

    asm.label("_gh_root_loop")
    asm.cmp(23, 22)
    asm.b_cond("hs", "_gh_done")

    asm.cbnz(23, "_gh_chk_i1")
    asm.lsl_imm(9, 19, 1)
    asm.add_imm(9, 9, 1)
    asm.ucvtf_d_x(9, 9)
    asm.fsqrt_d(10, 9)
    asm.fmov_d(0, 9)
    asm.bl("_log_d")
    asm.ldr_d_lit(1, "k_gh_p1")
    asm.fmul_d(0, 0, 1)
    asm.bl("_exp_d")
    asm.ldr_d_lit(1, "k_gh_c1")
    asm.fmsub_d(8, 1, 0, 10)
    asm.b("_gh_init_done")

    asm.label("_gh_chk_i1")
    asm.cmp_imm(23, 1)
    asm.b_cond("ne", "_gh_chk_i2")
    asm.ucvtf_d_x(0, 19)
    asm.bl("_log_d")
    asm.ldr_d_lit(1, "k_gh_p2")
    asm.fmul_d(0, 0, 1)
    asm.bl("_exp_d")
    asm.ldr_d_lit(1, "k_gh_c2")
    asm.fmul_d(0, 0, 1)
    asm.fdiv_d(0, 0, 8)
    asm.fsub_d(8, 8, 0)
    asm.b("_gh_init_done")

    asm.label("_gh_chk_i2")
    asm.cmp_imm(23, 2)
    asm.b_cond("ne", "_gh_chk_i3")
    asm.sub_imm(9, 19, 1)
    asm.ldr_d_reg_lsl3(0, 20, 9)
    asm.ldr_d_lit(1, "k_gh_186")
    asm.ldr_d_lit(2, "k_gh_086")
    asm.fmul_d(8, 8, 1)
    asm.fmsub_d(8, 2, 0, 8)
    asm.b("_gh_init_done")

    asm.label("_gh_chk_i3")
    asm.cmp_imm(23, 3)
    asm.b_cond("ne", "_gh_chk_i4")
    asm.sub_imm(9, 19, 2)
    asm.ldr_d_reg_lsl3(0, 20, 9)
    asm.ldr_d_lit(1, "k_gh_191")
    asm.ldr_d_lit(2, "k_gh_091")
    asm.fmul_d(8, 8, 1)
    asm.fmsub_d(8, 2, 0, 8)
    asm.b("_gh_init_done")

    asm.label("_gh_chk_i4")
    asm.sub(9, 19, 23)
    asm.add_imm(9, 9, 1)
    asm.ldr_d_reg_lsl3(0, 20, 9)
    asm.ldr_d_lit(1, "k_two")
    asm.fmsub_d(8, 1, 8, 0)
    asm.fneg_d(8, 8)

    asm.label("_gh_init_done")
    asm.movz(24, 0)
    asm.label("_gh_newt")
    asm.cmp_imm(24, 25)
    asm.b_cond("hs", "_gh_newt_done")
    asm.ldr_d_lit(9, "k_pim4")
    asm.ldr_d_lit(10, "k_zero")
    asm.movz(10, 1)
    asm.label("_gh_rec")
    asm.cmp(10, 19)
    asm.b_cond("hi", "_gh_rec_done")
    asm.fmov_d(11, 10)
    asm.fmov_d(10, 9)
    asm.ucvtf_d_x(0, 10)
    asm.ldr_d_lit(1, "k_two")
    asm.fdiv_d(1, 1, 0)
    asm.fsqrt_d(1, 1)
    asm.sub_imm(11, 10, 1)
    asm.ucvtf_d_x(2, 11)
    asm.fdiv_d(2, 2, 0)
    asm.fsqrt_d(2, 2)
    asm.fmul_d(9, 8, 1)
    asm.fmul_d(9, 9, 10)
    asm.fmsub_d(9, 2, 11, 9)
    asm.add_imm(10, 10, 1)
    asm.b("_gh_rec")

    asm.label("_gh_rec_done")
    asm.lsl_imm(11, 19, 1)
    asm.ucvtf_d_x(0, 11)
    asm.fsqrt_d(0, 0)
    asm.fmul_d(0, 0, 10)
    asm.fdiv_d(1, 9, 0)
    asm.fsub_d(8, 8, 1)
    asm.fabs_d(1, 1)
    asm.fabs_d(2, 8)
    asm.ldr_d_lit(3, "k_one")
    asm.fadd_d(2, 2, 3)
    asm.ldr_d_lit(3, "k_1e15")
    asm.fmul_d(2, 2, 3)
    asm.fcmp_d(1, 2)
    asm.b_cond("ls", "_gh_newt_done")
    asm.add_imm(24, 24, 1)
    asm.b("_gh_newt")

    asm.label("_gh_newt_done")
    asm.ldr_d_lit(9, "k_pim4")
    asm.ldr_d_lit(10, "k_zero")
    asm.movz(10, 1)
    asm.label("_gh_w_rec")
    asm.cmp(10, 19)
    asm.b_cond("hi", "_gh_w_done")
    asm.fmov_d(11, 10)
    asm.fmov_d(10, 9)
    asm.ucvtf_d_x(0, 10)
    asm.ldr_d_lit(1, "k_two")
    asm.fdiv_d(1, 1, 0)
    asm.fsqrt_d(1, 1)
    asm.sub_imm(11, 10, 1)
    asm.ucvtf_d_x(2, 11)
    asm.fdiv_d(2, 2, 0)
    asm.fsqrt_d(2, 2)
    asm.fmul_d(9, 8, 1)
    asm.fmul_d(9, 9, 10)
    asm.fmsub_d(9, 2, 11, 9)
    asm.add_imm(10, 10, 1)
    asm.b("_gh_w_rec")

    asm.label("_gh_w_done")
    asm.lsl_imm(11, 19, 1)
    asm.ucvtf_d_x(0, 11)
    asm.fsqrt_d(0, 0)
    asm.fmul_d(0, 0, 10)
    asm.fmul_d(0, 0, 0)
    asm.ldr_d_lit(1, "k_two")
    asm.fdiv_d(0, 1, 0)
    asm.bl("_log_d")
    asm.ldr_d_lit(1, "k_log_inv_sqrt_pi")
    asm.fadd_d(0, 0, 1)

    asm.sub_imm(9, 19, 1)
    asm.sub(9, 9, 23)
    asm.cmp(9, 23)
    asm.b_cond("ne", "_gh_sym")
    asm.ldr_d_lit(1, "k_zero")
    asm.str_d_reg_lsl3(1, 20, 23)
    asm.str_d_reg_lsl3(0, 21, 23)
    asm.b("_gh_next")
    asm.label("_gh_sym")
    asm.str_d_reg_lsl3(8, 20, 9)
    asm.fneg_d(1, 8)
    asm.str_d_reg_lsl3(1, 20, 23)
    asm.str_d_reg_lsl3(0, 21, 9)
    asm.str_d_reg_lsl3(0, 21, 23)

    asm.label("_gh_next")
    asm.add_imm(23, 23, 1)
    asm.b("_gh_root_loop")

    asm.label("_gh_done")
    asm.ldp_d_post(10, 11, SP, 16)
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_eval_re_all_subroutine(asm: Arm64Asm) -> None:
    """_eval_re_all(X0=theta, X1=u_modes, X2=grad_out, X3=need_grad) -> D0 = total_ll.

    Vectorizes Mode 0 (Logit) quadrature pairs (q, q+1) in 128-bit NEON FP64 (`V.2D`)
    using `_exp_2d`, `_log_2d`, `fmla.2d`, `fadd.2d`, `fmul.2d`, `bsl.16b`, `movi.2d #0`.
    """
    # Local stack offsets (relative to X27 = local frame pointer inside _eval_re_all)
    L_TOTAL_LL = 0
    L_R0 = 8
    L_R1 = 16
    L_G = 24
    L_SIGMA_U = 32
    L_SIG2 = 40
    L_U_HAT = 48
    L_TAU_HAT = 56
    L_MAX_LT = 64
    L_SUM_EXP = 72
    L_THETA = 80
    L_UMODES = 88
    L_GRADOUT = 96
    L_NEEDG = 104
    LOC_BYTES = 112

    asm.label("_eval_re_all")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 29, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.stp_d_pre(10, 11, SP, -16)
    asm.stp_d_pre(12, 13, SP, -16)
    asm.stp_d_pre(14, 15, SP, -16)
    asm.sub_imm(SP, SP, LOC_BYTES)
    asm.mov(27, SP)

    asm.str(0, 27, L_THETA)
    asm.str(1, 27, L_UMODES)
    asm.str(2, 27, L_GRADOUT)
    asm.str(3, 27, L_NEEDG)

    _ld_s(asm, 19, S_K)
    _ld_s(asm, 20, S_N)
    _ld_s(asm, 21, S_Q)
    _ld_s(asm, 22, S_MODE)

    # psi = clamp(theta[K], -14, 6); sigma_u = exp(psi)
    asm.ldr_d_reg_lsl3(0, 0, 19)
    asm.ldr_d_lit(1, "k_psi_clamp_lo")
    asm.fmax_d(0, 0, 1)
    asm.ldr_d_lit(1, "k_psi_clamp_hi")
    asm.fmin_d(0, 0, 1)
    asm.bl("_exp_d")
    asm.str_d(0, 27, L_SIGMA_U)
    asm.fmul_d(1, 0, 0)
    asm.str_d(1, 27, L_SIG2)

    # Zero grad_out if need_grad
    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_skip_zgrad")
    asm.ldr(0, 27, L_GRADOUT)
    asm.add_imm(1, 19, 1)
    _emit_zero_f64_buf(asm, 0, 1, "era_g")
    asm.label("_era_skip_zgrad")

    # xb_all[i] = dot(X[i], theta)
    _ld_s(asm, 23, S_IN_X)
    _ld_s(asm, 24, S_XB_ALL)
    asm.ldr(25, 27, L_THETA)
    asm.movz(26, 0)
    asm.label("_era_xb_loop")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_era_xb_done")
    asm.mul(9, 26, 19)
    asm.add(0, 23, 9, shift_lsl=3)
    asm.mov(1, 25)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 24, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_era_xb_loop")
    asm.label("_era_xb_done")

    asm.ldr_d_lit(0, "k_zero")
    asm.str_d(0, 27, L_TOTAL_LL)

    asm.movz(9, 0)
    asm.str(9, 27, L_G)

    asm.label("_era_panel_loop")
    asm.ldr(9, 27, L_G)
    _ld_s(asm, 10, S_G)
    asm.cmp(9, 10)
    asm.b_cond("hs", "_era_done")

    _ld_s(asm, 11, S_IN_OFFSETS)
    asm.ldr_reg_lsl3(12, 11, 9)
    asm.add_imm(13, 9, 1)
    asm.ldr_reg_lsl3(14, 11, 13)
    asm.str(12, 27, L_R0)
    asm.str(14, 27, L_R1)

    # Adaptive Newton for u_hat
    asm.ldr(15, 27, L_UMODES)
    asm.ldr_d_reg_lsl3(8, 15, 9)  # d8 = u
    asm.ldr_d(12, 27, L_SIGMA_U)
    asm.ldr_d(13, 27, L_SIG2)

    asm.movz(23, 0)  # newton iter 0..11
    asm.label("_era_unewt")
    asm.cmp_imm(23, 12)
    asm.b_cond("hs", "_era_unewt_done")
    asm.fneg_d(14, 8)          # h1 = -u
    asm.ldr_d_lit(15, "k_one")  # h2 = 1.0
    asm.ldr(24, 27, L_R0)
    asm.ldr(25, 27, L_R1)
    _ld_s(asm, 26, S_IN_Y)
    asm.label("_era_unewt_r")
    asm.cmp(24, 25)
    asm.b_cond("hs", "_era_unewt_step")
    _ld_s(asm, 9, S_XB_ALL)
    asm.ldr_d_reg_lsl3(1, 9, 24)
    asm.fmadd_d(1, 12, 8, 1)
    asm.ldr_d_reg_lsl3(0, 26, 24)
    asm.mov(0, 22)
    asm.bl("_link_eval_d")
    asm.fmadd_d(14, 12, 1, 14)
    asm.fmadd_d(15, 13, 2, 15)
    asm.add_imm(24, 24, 1)
    asm.b("_era_unewt_r")

    asm.label("_era_unewt_step")
    asm.ldr_d_lit(1, "k_one")
    asm.fmax_d(15, 15, 1)
    asm.fdiv_d(0, 14, 15)  # step = h1 / max(h2, 1.0)
    asm.fadd_d(8, 8, 0)
    asm.fabs_d(0, 0)
    asm.fabs_d(2, 8)
    asm.fadd_d(2, 2, 1)
    asm.ldr_d_lit(3, "k_1e12")
    asm.fmul_d(2, 2, 3)
    asm.fcmp_d(0, 2)
    asm.b_cond("ls", "_era_unewt_done")
    asm.add_imm(23, 23, 1)
    asm.b("_era_unewt")

    asm.label("_era_unewt_done")
    # Final h2 at converged u -> tau_hat = 1/sqrt(max(h2, 1.0))
    asm.ldr_d_lit(15, "k_one")
    asm.ldr(24, 27, L_R0)
    asm.ldr(25, 27, L_R1)
    _ld_s(asm, 26, S_IN_Y)
    asm.label("_era_uh2_r")
    asm.cmp(24, 25)
    asm.b_cond("hs", "_era_uh2_done")
    _ld_s(asm, 9, S_XB_ALL)
    asm.ldr_d_reg_lsl3(1, 9, 24)
    asm.fmadd_d(1, 12, 8, 1)
    asm.ldr_d_reg_lsl3(0, 26, 24)
    asm.mov(0, 22)
    asm.bl("_link_eval_d")
    asm.fmadd_d(15, 13, 2, 15)
    asm.add_imm(24, 24, 1)
    asm.b("_era_uh2_r")

    asm.label("_era_uh2_done")
    asm.ldr(9, 27, L_G)
    asm.ldr(10, 27, L_UMODES)
    asm.str_d_reg_lsl3(8, 10, 9)
    asm.str_d(8, 27, L_U_HAT)
    asm.ldr_d_lit(1, "k_one")
    asm.fmax_d(15, 15, 1)
    asm.fsqrt_d(15, 15)
    asm.fdiv_d(15, 1, 15)
    asm.str_d(15, 27, L_TAU_HAT)

    # Zero grad_beta_q and grad_psi_q if need_grad
    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_q_dispatch")
    _ld_s(asm, 0, S_GRAD_BETA_Q)
    asm.mul(1, 21, 19)
    _emit_zero_f64_buf(asm, 0, 1, "gbq")
    _ld_s(asm, 0, S_GRAD_PSI_Q)
    asm.mov(1, 21)
    _emit_zero_f64_buf(asm, 0, 1, "gpq")

    asm.label("_era_q_dispatch")
    asm.cmp_imm(22, 2)
    asm.b_cond("eq", "_era_q_probit")

    # ---- Mode 0 (Logit): 2-wide 128-bit NEON FP64 quadrature pair loop ----
    asm.movz(23, 0)  # q = 0, 2, ...
    asm.label("_era_q2_loop")
    asm.cmp(23, 21)
    asm.b_cond("hs", "_era_lse_start")

    # Load z_2d = (nodes[q], nodes[q+1] or 0.0)
    _ld_s(asm, 9, S_NODES)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.add_imm(10, 23, 1)
    asm.cmp(10, 21)
    asm.b_cond("hs", "_era_z_single")
    asm.ldr_d_reg_lsl3(1, 9, 10)
    asm.ins_d_from_d0(0, 1, 1)
    asm.b("_era_z_ready")
    asm.label("_era_z_single")
    asm.ldr_d_lit(1, "k_zero")
    asm.ins_d_from_d0(0, 1, 1)

    asm.label("_era_z_ready")
    asm.orr_v16b(15, 0, 0)  # V15 = z_2d (preserved across _exp_2d/_log_2d)
    asm.ldr_d(1, 27, L_U_HAT)
    asm.dup_2d_elem0(8, 1)  # V8 = u_hat_2d
    asm.ldr_d(2, 27, L_TAU_HAT)
    asm.dup_2d_elem0(2, 2)
    asm.ldr_q_lit(3, "v_sqrt2")
    asm.fmul_2d(2, 2, 3)
    asm.fmla_2d(8, 2, 15)  # V8 = u_iq_2d = u_hat + sqrt2 * tau_hat * z_2d

    asm.ldr_d(1, 27, L_SIGMA_U)
    asm.dup_2d_elem0(9, 1)
    asm.fmul_2d(9, 9, 8)    # V9 = shift_2d = sigma_u * u_iq_2d
    asm.movi_2d_zero(10)    # V10 = g_i_2d
    asm.movi_2d_zero(11)    # V11 = sum_gi_2d

    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_q2_r_init")
    _ld_s(asm, 0, S_GRAD_PAIR)
    asm.lsl_imm(1, 19, 1)
    _emit_zero_f64_buf(asm, 0, 1, "gp_z")

    asm.label("_era_q2_r_init")
    asm.ldr(24, 27, L_R0)
    asm.ldr(25, 27, L_R1)
    asm.label("_era_q2_r_loop")
    asm.cmp(24, 25)
    asm.b_cond("hs", "_era_q2_r_done")

    _ld_s(asm, 9, S_XB_ALL)
    asm.ldr_d_reg_lsl3(0, 9, 24)
    asm.dup_2d_elem0(0, 0)
    asm.fadd_2d(12, 0, 9)  # V12 = eta_2d = xb_r + shift_2d

    # abs_eta = max(eta_2d, -eta_2d)
    asm.fneg_2d(0, 12)
    asm.fmax_2d(0, 12, 0)
    asm.fneg_2d(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(13, 0, 0)  # V13 = e_2d = exp(-|eta_2d|)

    asm.ldr_q_lit(1, "v_one")
    asm.fadd_2d(14, 1, 13)  # V14 = 1 + e_2d
    asm.orr_v16b(0, 14, 14)
    asm.bl("_log_2d")       # V0 = log(1 + e_2d)

    asm.movi_2d_zero(1)
    asm.fmax_2d(1, 12, 1)   # max(eta_2d, 0)
    asm.fadd_2d(0, 0, 1)    # V0 = log1p_exp(eta_2d)

    _ld_s(asm, 9, S_IN_Y)
    asm.ldr_d_reg_lsl3(1, 9, 24)
    asm.dup_2d_elem0(1, 1)  # V1 = y_r_2d
    asm.fsub_2d(10, 10, 0)
    asm.fmla_2d(10, 1, 12)  # g_i_2d += y_r * eta_2d - log1p_exp(eta_2d)

    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_q2_r_next")

    # mu_2d = bsl(eta_2d > 0, 1.0, e_2d) / (1 + e_2d)
    asm.movi_2d_zero(2)
    asm.fcmgt_2d(2, 12, 2)
    asm.ldr_q_lit(3, "v_one")
    asm.bsl_16b(2, 3, 13)
    asm.fdiv_2d(2, 2, 14)   # V2 = mu_2d
    asm.fsub_2d(14, 1, 2)   # V14 = gi_2d = y_r - mu_2d
    asm.fadd_2d(11, 11, 14)

    _ld_s(asm, 9, S_IN_X)
    asm.mul(10, 24, 19)
    asm.add(9, 9, 10, shift_lsl=3)
    _ld_s(asm, 10, S_GRAD_PAIR)
    asm.movz(11, 0)  # j
    asm.label("_era_q2_j")
    asm.cmp(11, 19)
    asm.b_cond("hs", "_era_q2_r_next")
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.dup_2d_elem0(0, 0)
    asm.ldr_q_reg_lsl4(1, 10, 11)
    asm.fmla_2d(1, 14, 0)
    asm.str_q_reg_lsl4(1, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_era_q2_j")

    asm.label("_era_q2_r_next")
    asm.add_imm(24, 24, 1)
    asm.b("_era_q2_r_loop")

    asm.label("_era_q2_r_done")
    # lt_2d = log_pw_2d + g_i_2d - 0.5 * u_iq_2d^2 + z_2d^2
    _ld_s(asm, 9, S_LOG_PW)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.add_imm(10, 23, 1)
    asm.cmp(10, 21)
    asm.b_cond("hs", "_era_lpw_single")
    asm.ldr_d_reg_lsl3(1, 9, 10)
    asm.ins_d_from_d0(0, 1, 1)
    asm.b("_era_lpw_ready")
    asm.label("_era_lpw_single")
    asm.ldr_d_lit(1, "k_zero")
    asm.ins_d_from_d0(0, 1, 1)
    asm.label("_era_lpw_ready")
    asm.fadd_2d(0, 0, 10)
    asm.ldr_q_lit(1, "v_half")
    asm.fmul_2d(2, 8, 8)
    asm.fmls_2d(0, 1, 2)
    asm.fmla_2d(0, 15, 15)  # V0 = lt_2d

    _ld_s(asm, 9, S_LOG_TERMS)
    asm.str_d_reg_lsl3(0, 9, 23)
    asm.add_imm(10, 23, 1)
    asm.cmp(10, 21)
    asm.b_cond("hs", "_era_q2_store_grad")
    asm.dup_2d_elem1(1, 0)
    asm.str_d_reg_lsl3(1, 9, 10)

    asm.label("_era_q2_store_grad")
    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_q2_next")

    asm.fmul_2d(0, 11, 9)  # psi_q_2d = sum_gi_2d * shift_2d
    _ld_s(asm, 9, S_GRAD_PSI_Q)
    asm.str_d_reg_lsl3(0, 9, 23)
    asm.add_imm(10, 23, 1)
    asm.cmp(10, 21)
    asm.b_cond("hs", "_era_q2_cpy_b0")
    asm.dup_2d_elem1(1, 0)
    asm.str_d_reg_lsl3(1, 9, 10)

    asm.label("_era_q2_cpy_b0")
    _ld_s(asm, 9, S_GRAD_PAIR)
    _ld_s(asm, 11, S_GRAD_BETA_Q)
    asm.mul(12, 23, 19)
    asm.add(12, 11, 12, shift_lsl=3)  # dst0 = &grad_beta_q[q * K]
    asm.add_imm(10, 23, 1)
    asm.cmp(10, 21)
    asm.b_cond("hs", "_era_q2_cpy_only0")
    asm.mul(13, 10, 19)
    asm.add(13, 11, 13, shift_lsl=3)  # dst1 = &grad_beta_q[(q+1) * K]
    asm.movz(14, 0)
    asm.label("_era_q2_cb_both")
    asm.cmp(14, 19)
    asm.b_cond("hs", "_era_q2_next")
    asm.ldr_q_reg_lsl4(0, 9, 14)
    asm.str_d_reg_lsl3(0, 12, 14)
    asm.dup_2d_elem1(1, 0)
    asm.str_d_reg_lsl3(1, 13, 14)
    asm.add_imm(14, 14, 1)
    asm.b("_era_q2_cb_both")

    asm.label("_era_q2_cpy_only0")
    asm.movz(14, 0)
    asm.label("_era_q2_cb_single")
    asm.cmp(14, 19)
    asm.b_cond("hs", "_era_q2_next")
    asm.ldr_q_reg_lsl4(0, 9, 14)
    asm.str_d_reg_lsl3(0, 12, 14)
    asm.add_imm(14, 14, 1)
    asm.b("_era_q2_cb_single")

    asm.label("_era_q2_next")
    asm.add_imm(23, 23, 2)
    asm.b("_era_q2_loop")

    # ---- Mode 2 (Probit): scalar quadrature loop ----
    asm.label("_era_q_probit")
    asm.movz(23, 0)  # q
    asm.label("_era_qp_loop")
    asm.cmp(23, 21)
    asm.b_cond("hs", "_era_lse_start")

    _ld_s(asm, 9, S_NODES)
    asm.ldr_d_reg_lsl3(8, 9, 23)  # z
    asm.ldr_d(1, 27, L_U_HAT)
    asm.ldr_d(2, 27, L_TAU_HAT)
    asm.ldr_d_lit(3, "k_sqrt2")
    asm.fmul_d(2, 2, 3)
    asm.fmadd_d(9, 2, 8, 1)       # d9 = u_iq
    asm.ldr_d(1, 27, L_SIGMA_U)
    asm.fmul_d(10, 1, 9)          # d10 = shift
    asm.ldr_d_lit(11, "k_zero")   # d11 = g_i
    asm.ldr_d_lit(12, "k_zero")   # d12 = grad_psi_q

    asm.ldr(24, 27, L_R0)
    asm.ldr(25, 27, L_R1)
    asm.label("_era_qp_r")
    asm.cmp(24, 25)
    asm.b_cond("hs", "_era_qp_r_done")
    _ld_s(asm, 13, S_XB_ALL)
    asm.ldr_d_reg_lsl3(1, 13, 24)
    asm.fadd_d(1, 1, 10)
    _ld_s(asm, 14, S_IN_Y)
    asm.ldr_d_reg_lsl3(0, 14, 24)
    asm.mov(0, 22)
    asm.bl("_link_eval_d")
    asm.fadd_d(11, 11, 0)
    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_qp_r_next")
    asm.fmadd_d(12, 1, 10, 12)
    _ld_s(asm, 13, S_IN_X)
    asm.mul(14, 24, 19)
    asm.add(13, 13, 14, shift_lsl=3)
    _ld_s(asm, 14, S_GRAD_BETA_Q)
    asm.mul(15, 23, 19)
    asm.add(14, 14, 15, shift_lsl=3)
    asm.movz(15, 0)
    asm.label("_era_qp_j")
    asm.cmp(15, 19)
    asm.b_cond("hs", "_era_qp_r_next")
    asm.ldr_d_reg_lsl3(2, 13, 15)
    asm.ldr_d_reg_lsl3(3, 14, 15)
    asm.fmadd_d(3, 1, 2, 3)
    asm.str_d_reg_lsl3(3, 14, 15)
    asm.add_imm(15, 15, 1)
    asm.b("_era_qp_j")

    asm.label("_era_qp_r_next")
    asm.add_imm(24, 24, 1)
    asm.b("_era_qp_r")

    asm.label("_era_qp_r_done")
    _ld_s(asm, 13, S_LOG_PW)
    asm.ldr_d_reg_lsl3(0, 13, 23)
    asm.fadd_d(0, 0, 11)
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(2, 9, 9)
    asm.fmsub_d(0, 1, 2, 0)
    asm.fmadd_d(0, 8, 8, 0)
    _ld_s(asm, 14, S_LOG_TERMS)
    asm.str_d_reg_lsl3(0, 14, 23)

    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_qp_next")
    _ld_s(asm, 15, S_GRAD_PSI_Q)
    asm.str_d_reg_lsl3(12, 15, 23)

    asm.label("_era_qp_next")
    asm.add_imm(23, 23, 1)
    asm.b("_era_qp_loop")

    # ---- Log-sum-exp and gradient aggregation across q = 0..Q-1 ----
    asm.label("_era_lse_start")
    _ld_s(asm, 9, S_LOG_TERMS)
    asm.ldr_d_lit(8, "k_neg_inf")  # max_lt
    asm.movz(23, 0)
    asm.label("_era_max_lt")
    asm.cmp(23, 21)
    asm.b_cond("hs", "_era_max_lt_done")
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.fmax_d(8, 8, 0)
    asm.add_imm(23, 23, 1)
    asm.b("_era_max_lt")

    asm.label("_era_max_lt_done")
    asm.str_d(8, 27, L_MAX_LT)
    asm.ldr_d_lit(9, "k_zero")  # sum_exp
    asm.movz(23, 0)
    asm.label("_era_sumexp")
    asm.cmp(23, 21)
    asm.b_cond("hs", "_era_sumexp_done")
    _ld_s(asm, 10, S_LOG_TERMS)
    asm.ldr_d_reg_lsl3(0, 10, 23)
    asm.fsub_d(0, 0, 8)
    asm.bl("_exp_d")
    asm.fadd_d(9, 9, 0)
    asm.add_imm(23, 23, 1)
    asm.b("_era_sumexp")

    asm.label("_era_sumexp_done")
    asm.str_d(9, 27, L_SUM_EXP)
    asm.ldr_d(0, 27, L_TAU_HAT)
    asm.bl("_log_d")
    asm.fmov_d(10, 0)
    asm.ldr_d(0, 27, L_SUM_EXP)
    asm.bl("_log_d")
    asm.fadd_d(0, 0, 10)
    asm.ldr_d(1, 27, L_MAX_LT)
    asm.fadd_d(0, 0, 1)
    asm.ldr_d(1, 27, L_TOTAL_LL)
    asm.fadd_d(1, 1, 0)
    asm.str_d(1, 27, L_TOTAL_LL)

    asm.ldr(3, 27, L_NEEDG)
    asm.cbz(3, "_era_panel_next")

    asm.ldr_d_lit(0, "k_one")
    asm.ldr_d(1, 27, L_SUM_EXP)
    asm.fdiv_d(9, 0, 1)  # d9 = inv_sum
    asm.ldr_d(8, 27, L_MAX_LT)

    asm.movz(23, 0)
    asm.label("_era_agg_q")
    asm.cmp(23, 21)
    asm.b_cond("hs", "_era_panel_next")
    _ld_s(asm, 10, S_LOG_TERMS)
    asm.ldr_d_reg_lsl3(0, 10, 23)
    asm.fsub_d(0, 0, 8)
    asm.bl("_exp_d")
    asm.fmul_d(0, 0, 9)  # d0 = omega

    asm.ldr(11, 27, L_GRADOUT)
    _ld_s(asm, 12, S_GRAD_BETA_Q)
    asm.mul(13, 23, 19)
    asm.add(12, 12, 13, shift_lsl=3)
    asm.movz(14, 0)
    asm.label("_era_agg_j")
    asm.cmp(14, 19)
    asm.b_cond("hs", "_era_agg_psi")
    asm.ldr_d_reg_lsl3(1, 12, 14)
    asm.ldr_d_reg_lsl3(2, 11, 14)
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 11, 14)
    asm.add_imm(14, 14, 1)
    asm.b("_era_agg_j")

    asm.label("_era_agg_psi")
    _ld_s(asm, 13, S_GRAD_PSI_Q)
    asm.ldr_d_reg_lsl3(1, 13, 23)
    asm.ldr_d_reg_lsl3(2, 11, 19)
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 11, 19)

    asm.add_imm(23, 23, 1)
    asm.b("_era_agg_q")

    asm.label("_era_panel_next")
    asm.ldr(9, 27, L_G)
    asm.add_imm(9, 9, 1)
    asm.str(9, 27, L_G)
    asm.b("_era_panel_loop")

    asm.label("_era_done")
    asm.ldr_d(0, 27, L_TOTAL_LL)
    asm.add_imm(SP, SP, LOC_BYTES)
    asm.ldp_d_post(14, 15, SP, 16)
    asm.ldp_d_post(12, 13, SP, 16)
    asm.ldp_d_post(10, 11, SP, 16)
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(27, 29, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_run_re_subroutine(asm: Arm64Asm) -> None:
    """Mode 0 & Mode 2: Adaptive Gauss-Hermite Quadrature RE Logit/Probit solver."""
    asm.label("_run_re")
    asm.stp_pre(FP, LR, SP, -16)

    asm.bl("_gauss_hermite")

    # Set sig_e2 = 1.0 if mode==2 else pi^2/3
    _ld_s(asm, 9, S_MODE)
    asm.cmp_imm(9, 2)
    asm.b_cond("ne", "_re_sige_logit")
    asm.ldr_d_lit(0, "k_one")
    asm.b("_re_sige_store")
    asm.label("_re_sige_logit")
    asm.ldr_d_lit(0, "k_sig_e2_logit")
    asm.label("_re_sige_store")
    _st_sd(asm, 0, S_SIG_E2)

    # ---- Pooled GLM warm-start ----
    _ld_s(asm, 19, S_K)
    _ld_s(asm, 20, S_N)
    _ld_s(asm, 21, S_MODE)
    _ld_s(asm, 0, S_B_POOL)
    _emit_zero_f64_buf(asm, 0, 19, "bp_z")

    asm.movz(22, 0)  # it = 0..59
    asm.label("_pool_loop")
    asm.cmp_imm(22, 60)
    asm.b_cond("hs", "_pool_done")

    _ld_s(asm, 0, S_G_POOL)
    _emit_zero_f64_buf(asm, 0, 19, "gpool_z")
    _ld_s(asm, 0, S_H_POOL)
    asm.mul(1, 19, 19)
    _emit_zero_f64_buf(asm, 0, 1, "hp_z")

    asm.ldr_d_lit(8, "k_zero")  # ll_pooled
    asm.movz(23, 0)  # i
    asm.label("_pool_obs")
    asm.cmp(23, 20)
    asm.b_cond("hs", "_pool_obs_done")
    _ld_s(asm, 9, S_IN_X)
    asm.mul(10, 23, 19)
    asm.add(0, 9, 10, shift_lsl=3)
    _ld_s(asm, 1, S_B_POOL)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.fmov_d(1, 0)  # eta
    _ld_s(asm, 9, S_IN_Y)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.mov(0, 21)
    asm.bl("_link_eval_d")  # D0=ll, D1=gi, D2=hi
    asm.fadd_d(8, 8, 0)

    _ld_s(asm, 9, S_IN_X)
    asm.mul(10, 23, 19)
    asm.add(9, 9, 10, shift_lsl=3)
    _ld_s(asm, 10, S_G_POOL)
    _ld_s(asm, 11, S_H_POOL)
    asm.movz(12, 0)  # r
    asm.label("_pool_r")
    asm.cmp(12, 19)
    asm.b_cond("hs", "_pool_obs_next")
    asm.ldr_d_reg_lsl3(3, 9, 12)
    asm.ldr_d_reg_lsl3(4, 10, 12)
    asm.fmadd_d(4, 1, 3, 4)
    asm.str_d_reg_lsl3(4, 10, 12)
    asm.fmul_d(5, 2, 3)  # hr
    asm.mul(13, 12, 19)
    asm.movz(14, 0)
    asm.label("_pool_c")
    asm.cmp(14, 19)
    asm.b_cond("hs", "_pool_r_next")
    asm.ldr_d_reg_lsl3(6, 9, 14)
    asm.add(15, 13, 14)
    asm.ldr_d_reg_lsl3(7, 11, 15)
    asm.fmadd_d(7, 5, 6, 7)
    asm.str_d_reg_lsl3(7, 11, 15)
    asm.add_imm(14, 14, 1)
    asm.b("_pool_c")
    asm.label("_pool_r_next")
    asm.add_imm(12, 12, 1)
    asm.b("_pool_r")

    asm.label("_pool_obs_next")
    asm.add_imm(23, 23, 1)
    asm.b("_pool_obs")

    asm.label("_pool_obs_done")
    _st_sd(asm, 8, S_LL_POOLED)
    _ld_s(asm, 0, S_G_POOL)
    asm.mov(1, 19)
    asm.bl("_max_abs_vec")
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_pool_done")
    asm.ldr_d_lit(1, "k_tol_pool")
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_pool_done")

    _ld_s(asm, 0, S_H_POOL)
    _ld_s(asm, 1, S_G_POOL)
    asm.mov(2, 19)
    _ld_s(asm, 3, S_STEP_P)
    asm.bl("_solve_linear")
    asm.cbnz(0, "_pool_done")

    _ld_s(asm, 0, S_G_POOL)
    _ld_s(asm, 1, S_STEP_P)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.ldr_d_lit(1, "k_zero")
    asm.fmax_d(9, 0, 1)  # d9 = slope

    asm.ldr_d_lit(10, "k_one")  # d10 = alpha
    asm.label("_pool_ls")
    asm.ldr_d_lit(1, "k_alpha_min")
    asm.fcmp_d(10, 1)
    asm.b_cond("lt", "_pool_done")

    _ld_s(asm, 9, S_B_POOL)
    _ld_s(asm, 10, S_STEP_P)
    _ld_s(asm, 11, S_CAND_P)
    asm.movz(12, 0)
    asm.label("_pool_cand_set")
    asm.cmp(12, 19)
    asm.b_cond("hs", "_pool_cand_eval")
    asm.ldr_d_reg_lsl3(0, 9, 12)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.fmadd_d(0, 10, 1, 0)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_pool_cand_set")

    asm.label("_pool_cand_eval")
    asm.ldr_d_lit(11, "k_zero")  # cll
    asm.movz(23, 0)
    asm.label("_pool_cll_obs")
    asm.cmp(23, 20)
    asm.b_cond("hs", "_pool_cll_chk")
    _ld_s(asm, 9, S_IN_X)
    asm.mul(10, 23, 19)
    asm.add(0, 9, 10, shift_lsl=3)
    _ld_s(asm, 1, S_CAND_P)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.fmov_d(1, 0)
    _ld_s(asm, 9, S_IN_Y)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.mov(0, 21)
    asm.bl("_link_eval_d")
    asm.fadd_d(11, 11, 0)
    asm.add_imm(23, 23, 1)
    asm.b("_pool_cll_obs")

    asm.label("_pool_cll_chk")
    asm.ldr_d_lit(1, "k_armijo")
    asm.fmul_d(1, 1, 10)
    asm.fmul_d(1, 1, 9)
    asm.fadd_d(1, 8, 1)
    asm.ldr_d_lit(2, "k_eps_ll")
    asm.fsub_d(1, 1, 2)
    asm.fcmp_d(11, 1)
    asm.b_cond("ge", "_pool_accept")
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(10, 10, 1)
    asm.b("_pool_ls")

    asm.label("_pool_accept")
    _ld_s(asm, 9, S_CAND_P)
    _ld_s(asm, 10, S_B_POOL)
    asm.movz(11, 0)
    asm.label("_pool_cpy_b")
    asm.cmp(11, 19)
    asm.b_cond("hs", "_pool_chk_step")
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_pool_cpy_b")

    asm.label("_pool_chk_step")
    _ld_s(asm, 0, S_STEP_P)
    asm.mov(1, 19)
    asm.bl("_max_abs_vec")
    asm.fmul_d(0, 0, 10)
    asm.ldr_d_lit(1, "k_tol_step_pool")
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", "_pool_done")
    asm.add_imm(22, 22, 1)
    asm.b("_pool_loop")

    asm.label("_pool_done")
    _ld_s(asm, 0, S_H_POOL)
    asm.mov(1, 19)
    _ld_s(asm, 2, S_VCE_POOL)
    asm.bl("_invert_mat")

    # ---- Coarse 4-point grid search over sigma_u ----
    _ld_s(asm, 0, S_U_MODES)
    _ld_s(asm, 1, S_G)
    _emit_zero_f64_buf(asm, 0, 1, "um_z")
    asm.ldr_d_lit(8, "k_neg_inf")  # best_ll

    for gi in range(4):
        _ld_s(asm, 0, S_TMP_MODES)
        _ld_s(asm, 1, S_G)
        _emit_zero_f64_buf(asm, 0, 1, f"tm_z_{gi}")
        asm.ldr_d_lit(9, f"k_grid_{gi}")
        asm.fmul_d(0, 9, 9)
        _ld_sd(asm, 1, S_SIG_E2)
        asm.fdiv_d(0, 0, 1)
        asm.ldr_d_lit(1, "k_one")
        asm.fadd_d(0, 0, 1)
        asm.fsqrt_d(10, 0)  # scale

        _ld_s(asm, 11, S_B_POOL)
        _ld_s(asm, 12, S_CAND)
        asm.movz(13, 0)
        asm.label(f"_grid_b_{gi}")
        asm.cmp(13, 19)
        asm.b_cond("hs", f"_grid_psi_{gi}")
        asm.ldr_d_reg_lsl3(0, 11, 13)
        asm.fmul_d(0, 0, 10)
        asm.str_d_reg_lsl3(0, 12, 13)
        asm.add_imm(13, 13, 1)
        asm.b(f"_grid_b_{gi}")
        asm.label(f"_grid_psi_{gi}")
        asm.fmov_d(0, 9)
        asm.bl("_log_d")
        _ld_s(asm, 12, S_CAND)
        asm.str_d_reg_lsl3(0, 12, 19)

        _ld_s(asm, 0, S_CAND)
        _ld_s(asm, 1, S_TMP_MODES)
        _ld_s(asm, 2, S_GRAD)
        asm.movz(3, 0)
        asm.bl("_eval_re_all")
        asm.fcmp_d(0, 8)
        asm.b_cond("le", f"_grid_next_{gi}")
        asm.fmov_d(8, 0)
        _ld_s(asm, 9, S_CAND)
        _ld_s(asm, 10, S_THETA)
        _ld_s(asm, 11, S_DIM)
        asm.movz(12, 0)
        asm.label(f"_grid_ct_{gi}")
        asm.cmp(12, 11)
        asm.b_cond("hs", f"_grid_cu_{gi}")
        asm.ldr_d_reg_lsl3(0, 9, 12)
        asm.str_d_reg_lsl3(0, 10, 12)
        asm.add_imm(12, 12, 1)
        asm.b(f"_grid_ct_{gi}")
        asm.label(f"_grid_cu_{gi}")
        _ld_s(asm, 9, S_TMP_MODES)
        _ld_s(asm, 10, S_U_MODES)
        _ld_s(asm, 11, S_G)
        asm.movz(12, 0)
        asm.label(f"_grid_cu_l_{gi}")
        asm.cmp(12, 11)
        asm.b_cond("hs", f"_grid_next_{gi}")
        asm.ldr_d_reg_lsl3(0, 9, 12)
        asm.str_d_reg_lsl3(0, 10, 12)
        asm.add_imm(12, 12, 1)
        asm.b(f"_grid_cu_l_{gi}")
        asm.label(f"_grid_next_{gi}")

    # Initial eval with gradient
    _ld_s(asm, 0, S_THETA)
    _ld_s(asm, 1, S_U_MODES)
    _ld_s(asm, 2, S_GRAD)
    asm.movz(3, 1)
    asm.bl("_eval_re_all")
    _st_sd(asm, 0, S_LL)

    # Init inv_h
    _ld_s(asm, 20, S_DIM)
    _ld_s(asm, 0, S_INV_H)
    asm.mul(1, 20, 20)
    _emit_zero_f64_buf(asm, 0, 1, "invh_z")
    _ld_s(asm, 9, S_VCE_POOL)
    _ld_s(asm, 10, S_INV_H)
    asm.movz(11, 0)
    asm.label("_invh_r")
    asm.cmp(11, 19)
    asm.b_cond("hs", "_invh_last")
    asm.movz(12, 0)
    asm.label("_invh_c")
    asm.cmp(12, 19)
    asm.b_cond("hs", "_invh_r_next")
    asm.mul(13, 11, 19)
    asm.add(13, 13, 12)
    asm.mul(14, 11, 20)
    asm.add(14, 14, 12)
    asm.ldr_d_reg_lsl3(0, 9, 13)
    asm.str_d_reg_lsl3(0, 10, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_invh_c")
    asm.label("_invh_r_next")
    asm.add_imm(11, 11, 1)
    asm.b("_invh_r")
    asm.label("_invh_last")
    asm.mul(13, 19, 20)
    asm.add(13, 13, 19)
    asm.ldr_d_lit(0, "k_005")
    asm.str_d_reg_lsl3(0, 10, 13)

    # ---- BFGS Loop ----
    _ld_s(asm, 0, S_GRAD)
    asm.mov(1, 20)
    asm.bl("_max_abs_vec")
    _ld_sd(asm, 1, S_TOL)
    asm.fcmp_d(0, 1)
    asm.movz(21, 0)  # converged
    asm.b_cond("hi", "_bfgs_not_conv0")
    asm.movz(21, 1)
    asm.label("_bfgs_not_conv0")
    asm.movz(22, 0)  # iters

    asm.label("_bfgs_loop")
    asm.cbnz(21, "_bfgs_done")
    _ld_s(asm, 9, S_MAX_ITER)
    asm.cmp(22, 9)
    asm.b_cond("hs", "_bfgs_done")
    asm.add_imm(22, 22, 1)

    # dir = inv_h * grad
    _ld_s(asm, 23, S_INV_H)
    _ld_s(asm, 24, S_GRAD)
    _ld_s(asm, 25, S_DIR)
    asm.movz(26, 0)
    asm.label("_bfgs_dir_r")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_bfgs_dir_done")
    asm.mul(9, 26, 20)
    asm.add(0, 23, 9, shift_lsl=3)
    asm.mov(1, 24)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 25, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_bfgs_dir_r")
    asm.label("_bfgs_dir_done")

    _ld_s(asm, 0, S_GRAD)
    _ld_s(asm, 1, S_DIR)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_bfgs_slope_ok")

    # Reset inv_h = 0.1 * I
    _ld_s(asm, 0, S_INV_H)
    asm.mul(1, 20, 20)
    _emit_zero_f64_buf(asm, 0, 1, "invh_rst")
    _ld_s(asm, 9, S_INV_H)
    _ld_s(asm, 10, S_GRAD)
    _ld_s(asm, 11, S_DIR)
    asm.ldr_d_lit(0, "k_01")
    asm.movz(12, 0)
    asm.label("_bfgs_rst_l")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_bfgs_rst_slope")
    asm.mul(13, 12, 20)
    asm.add(13, 13, 12)
    asm.str_d_reg_lsl3(0, 9, 13)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_bfgs_rst_l")
    asm.label("_bfgs_rst_slope")
    _ld_s(asm, 0, S_GRAD)
    _ld_s(asm, 1, S_DIR)
    asm.mov(2, 20)
    asm.bl("_dot_neon")

    asm.label("_bfgs_slope_ok")
    _st_sd(asm, 0, S_SLOPE)

    # Armijo backtracking line search
    asm.ldr_d_lit(8, "k_one")  # alpha
    asm.movz(23, 0)  # accepted
    asm.label("_bfgs_ls")
    asm.ldr_d_lit(1, "k_alpha_min")
    asm.fcmp_d(8, 1)
    asm.b_cond("lt", "_bfgs_ls_end")

    _ld_s(asm, 9, S_THETA)
    _ld_s(asm, 10, S_DIR)
    _ld_s(asm, 11, S_CAND)
    asm.movz(12, 0)
    asm.label("_bfgs_cand_l")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_bfgs_cand_clamp")
    asm.ldr_d_reg_lsl3(0, 9, 12)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.fmadd_d(0, 8, 1, 0)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_bfgs_cand_l")
    asm.label("_bfgs_cand_clamp")
    asm.ldr_d_reg_lsl3(0, 11, 19)
    asm.ldr_d_lit(1, "k_psi_lo")
    asm.fmax_d(0, 0, 1)
    asm.ldr_d_lit(1, "k_psi_hi")
    asm.fmin_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 11, 19)

    _ld_s(asm, 0, S_CAND)
    _ld_s(asm, 1, S_U_MODES)
    _ld_s(asm, 2, S_NEXT_GRAD)
    asm.movz(3, 0)
    asm.bl("_eval_re_all")
    _ld_sd(asm, 1, S_LL)
    _ld_sd(asm, 2, S_SLOPE)
    asm.ldr_d_lit(3, "k_armijo")
    asm.fmul_d(3, 3, 8)
    asm.fmul_d(3, 3, 2)
    asm.fadd_d(1, 1, 3)
    asm.ldr_d_lit(4, "k_eps_ll")
    asm.fsub_d(1, 1, 4)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_bfgs_ls_accept")
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(8, 8, 1)
    asm.b("_bfgs_ls")
    asm.label("_bfgs_ls_accept")
    _st_sd(asm, 0, S_NEXT_LL)
    asm.movz(23, 1)
    asm.b("_bfgs_ls_end")

    asm.label("_bfgs_ls_end")
    asm.cbz(23, "_bfgs_done")

    _ld_s(asm, 0, S_CAND)
    _ld_s(asm, 1, S_U_MODES)
    _ld_s(asm, 2, S_NEXT_GRAD)
    asm.movz(3, 1)
    asm.bl("_eval_re_all")

    # s = cand - theta; y = grad - next_grad; theta = cand; ll = next_ll; grad = next_grad
    _ld_s(asm, 9, S_CAND)
    _ld_s(asm, 10, S_THETA)
    _ld_s(asm, 11, S_GRAD)
    _ld_s(asm, 12, S_NEXT_GRAD)
    _ld_s(asm, 13, S_S_VEC)
    _ld_s(asm, 14, S_Y_VEC)
    asm.ldr_d_lit(8, "k_zero")   # s_norm2
    asm.ldr_d_lit(9, "k_zero")   # y_norm2
    asm.movz(15, 0)
    asm.label("_bfgs_sy_l")
    asm.cmp(15, 20)
    asm.b_cond("hs", "_bfgs_sy_done")
    asm.ldr_d_reg_lsl3(0, 9, 15)
    asm.ldr_d_reg_lsl3(1, 10, 15)
    asm.fsub_d(2, 0, 1)
    asm.str_d_reg_lsl3(2, 13, 15)
    asm.fmadd_d(8, 2, 2, 8)
    asm.str_d_reg_lsl3(0, 10, 15)
    asm.ldr_d_reg_lsl3(3, 11, 15)
    asm.ldr_d_reg_lsl3(4, 12, 15)
    asm.fsub_d(5, 3, 4)
    asm.str_d_reg_lsl3(5, 14, 15)
    asm.fmadd_d(9, 5, 5, 9)
    asm.str_d_reg_lsl3(4, 11, 15)
    asm.add_imm(15, 15, 1)
    asm.b("_bfgs_sy_l")

    asm.label("_bfgs_sy_done")
    _ld_sd(asm, 0, S_NEXT_LL)
    _st_sd(asm, 0, S_LL)

    _ld_s(asm, 0, S_Y_VEC)
    _ld_s(asm, 1, S_S_VEC)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.fmov_d(10, 0)  # ys
    asm.fsqrt_d(8, 8)
    asm.fsqrt_d(9, 9)
    asm.fmul_d(1, 8, 9)
    asm.ldr_d_lit(2, "k_tol_bfgs")
    asm.fmul_d(1, 1, 2)
    asm.fcmp_d(10, 1)
    asm.b_cond("le", "_bfgs_chk_conv")

    # rho_b = 1 / ys; hy = inv_h * y; yhy = y . hy
    asm.ldr_d_lit(0, "k_one")
    asm.fdiv_d(8, 0, 10)  # d8 = rho_b
    _ld_s(asm, 23, S_INV_H)
    _ld_s(asm, 24, S_Y_VEC)
    _ld_s(asm, 25, S_HY)
    asm.movz(26, 0)
    asm.label("_bfgs_hy_l")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_bfgs_yhy")
    asm.mul(9, 26, 20)
    asm.add(0, 23, 9, shift_lsl=3)
    asm.mov(1, 24)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 25, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_bfgs_hy_l")

    asm.label("_bfgs_yhy")
    _ld_s(asm, 0, S_Y_VEC)
    _ld_s(asm, 1, S_HY)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.fmul_d(1, 8, 8)
    asm.fmadd_d(9, 1, 0, 8)  # d9 = coef = rho_b + rho_b^2 * yhy

    _ld_s(asm, 10, S_S_VEC)
    _ld_s(asm, 11, S_HY)
    _ld_s(asm, 12, S_INV_H)
    asm.movz(13, 0)  # r
    asm.label("_bfgs_upd_r")
    asm.cmp(13, 20)
    asm.b_cond("hs", "_bfgs_chk_conv")
    asm.ldr_d_reg_lsl3(0, 10, 13)  # sr
    asm.ldr_d_reg_lsl3(1, 11, 13)  # hyr
    asm.mul(14, 13, 20)
    asm.movz(15, 0)  # c
    asm.label("_bfgs_upd_c")
    asm.cmp(15, 20)
    asm.b_cond("hs", "_bfgs_upd_r_next")
    asm.ldr_d_reg_lsl3(2, 10, 15)  # sc
    asm.ldr_d_reg_lsl3(3, 11, 15)  # hyc
    asm.fmul_d(4, 0, 2)
    asm.fmul_d(5, 0, 3)
    asm.fmadd_d(5, 1, 2, 5)
    asm.add(16, 14, 15)
    asm.ldr_d_reg_lsl3(6, 12, 16)
    asm.fmadd_d(6, 9, 4, 6)
    asm.fmsub_d(6, 8, 5, 6)
    asm.str_d_reg_lsl3(6, 12, 16)
    asm.add_imm(15, 15, 1)
    asm.b("_bfgs_upd_c")
    asm.label("_bfgs_upd_r_next")
    asm.add_imm(13, 13, 1)
    asm.b("_bfgs_upd_r")

    asm.label("_bfgs_chk_conv")
    _ld_s(asm, 0, S_GRAD)
    asm.mov(1, 20)
    asm.bl("_max_abs_vec")
    _ld_sd(asm, 1, S_TOL)
    asm.fcmp_d(0, 1)
    asm.b_cond("hi", "_bfgs_chk_step")
    asm.movz(21, 1)
    asm.b("_bfgs_loop")
    asm.label("_bfgs_chk_step")
    _ld_s(asm, 0, S_S_VEC)
    asm.mov(1, 20)
    asm.bl("_max_abs_vec")
    _ld_sd(asm, 1, S_TOL)
    asm.ldr_d_lit(2, "k_tol_step_scale")
    asm.fmul_d(1, 1, 2)
    asm.fcmp_d(0, 1)
    asm.b_cond("hi", "_bfgs_loop")
    asm.movz(21, 1)
    asm.b("_bfgs_loop")

    # ---- Polish (up to 2 central-diff Newton steps if max|grad| > tol) ----
    asm.label("_bfgs_done")
    asm.movz(23, 0)  # pol = 0..1
    asm.label("_pol_loop")
    asm.cmp_imm(23, 2)
    asm.b_cond("hs", "_final_oim")
    _ld_s(asm, 0, S_GRAD)
    asm.mov(1, 20)
    asm.bl("_max_abs_vec")
    _ld_sd(asm, 1, S_TOL)
    asm.fcmp_d(0, 1)
    asm.b_cond("hi", "_pol_do")
    asm.movz(21, 1)
    asm.b("_final_oim")

    asm.label("_pol_do")
    asm.bl("_compute_fd_neg_hess")
    _ld_s(asm, 0, S_NEG_HESS)
    _ld_s(asm, 1, S_GRAD)
    asm.mov(2, 20)
    _ld_s(asm, 3, S_DIR)
    asm.bl("_solve_linear")
    asm.cbnz(0, "_final_oim")
    _ld_s(asm, 0, S_GRAD)
    _ld_s(asm, 1, S_DIR)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_final_oim")

    asm.ldr_d_lit(8, "k_one")
    asm.movz(24, 0)
    asm.label("_pol_ls")
    asm.ldr_d_lit(1, "k_alpha_min_pol")
    asm.fcmp_d(8, 1)
    asm.b_cond("lt", "_final_oim")
    _ld_s(asm, 9, S_THETA)
    _ld_s(asm, 10, S_DIR)
    _ld_s(asm, 11, S_CAND)
    asm.movz(12, 0)
    asm.label("_pol_cand")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_pol_c_clamp")
    asm.ldr_d_reg_lsl3(0, 9, 12)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.fmadd_d(0, 8, 1, 0)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_pol_cand")
    asm.label("_pol_c_clamp")
    asm.ldr_d_reg_lsl3(0, 11, 19)
    asm.ldr_d_lit(1, "k_psi_lo")
    asm.fmax_d(0, 0, 1)
    asm.ldr_d_lit(1, "k_psi_hi")
    asm.fmin_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 11, 19)

    _ld_s(asm, 0, S_CAND)
    _ld_s(asm, 1, S_U_MODES)
    _ld_s(asm, 2, S_NEXT_GRAD)
    asm.movz(3, 1)
    asm.bl("_eval_re_all")
    _ld_sd(asm, 1, S_LL)
    asm.ldr_d_lit(2, "k_eps_ll")
    asm.fsub_d(1, 1, 2)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_pol_accept")
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(8, 8, 1)
    asm.b("_pol_ls")

    asm.label("_pol_accept")
    _st_sd(asm, 0, S_LL)
    _ld_s(asm, 9, S_CAND)
    _ld_s(asm, 10, S_THETA)
    _ld_s(asm, 11, S_NEXT_GRAD)
    _ld_s(asm, 12, S_GRAD)
    asm.movz(13, 0)
    asm.label("_pol_cpy")
    asm.cmp(13, 20)
    asm.b_cond("hs", "_pol_chk")
    asm.ldr_d_reg_lsl3(0, 9, 13)
    asm.str_d_reg_lsl3(0, 10, 13)
    asm.ldr_d_reg_lsl3(1, 11, 13)
    asm.str_d_reg_lsl3(1, 12, 13)
    asm.add_imm(13, 13, 1)
    asm.b("_pol_cpy")
    asm.label("_pol_chk")
    asm.add_imm(22, 22, 1)
    asm.add_imm(23, 23, 1)
    asm.b("_pol_loop")

    # ---- Final OIM Hessian & VCE ----
    asm.label("_final_oim")
    _st_s(asm, 22, S_ITERS)
    _st_s(asm, 21, S_CONVERGED)
    asm.bl("_compute_fd_neg_hess")
    _ld_s(asm, 0, S_NEG_HESS)
    asm.mov(1, 20)
    _ld_s(asm, 2, S_VCE)
    asm.bl("_invert_mat")
    asm.cbz(0, "_re_print")
    _ld_s(asm, 9, S_NEG_HESS)
    asm.ldr_d_lit(1, "k_ridge")
    asm.movz(10, 0)
    asm.label("_re_ridge")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_re_inv2")
    asm.mul(11, 10, 20)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_re_ridge")
    asm.label("_re_inv2")
    _ld_s(asm, 0, S_NEG_HESS)
    asm.mov(1, 20)
    _ld_s(asm, 2, S_VCE)
    asm.bl("_invert_mat")

    # ---- Print RE results ----
    asm.label("_re_print")
    emit_write_literal(asm, "lbl_mode", b"MODE=")
    _ld_s(asm, 0, S_MODE)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_re0")

    emit_write_literal(asm, "lbl_ll", b"LL=")
    _ld_sd(asm, 0, S_LL)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re1")

    emit_write_literal(asm, "lbl_llp", b"LL_POOLED=")
    _ld_sd(asm, 0, S_LL_POOLED)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re2")

    emit_write_literal(asm, "lbl_lrrho", b"LR_RHO=")
    _ld_sd(asm, 0, S_LL)
    _ld_sd(asm, 1, S_LL_POOLED)
    asm.fsub_d(0, 0, 1)
    asm.ldr_d_lit(2, "k_two")
    asm.fmul_d(0, 0, 2)
    asm.ldr_d_lit(3, "k_zero")
    asm.fmax_d(0, 0, 3)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re3")

    _ld_s(asm, 9, S_THETA)
    asm.ldr_d_reg_lsl3(0, 9, 19)
    asm.bl("_exp_d")
    asm.fmov_d(8, 0)  # sigma_u

    emit_write_literal(asm, "lbl_sigu", b"SIGMA_U=")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re4")

    emit_write_literal(asm, "lbl_lnsig", b"LNSIG2U=")
    _ld_s(asm, 9, S_THETA)
    asm.ldr_d_reg_lsl3(0, 9, 19)
    asm.ldr_d_lit(1, "k_two")
    asm.fmul_d(0, 0, 1)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re5")

    emit_write_literal(asm, "lbl_rho", b"RHO=")
    asm.fmul_d(0, 8, 8)
    _ld_sd(asm, 1, S_SIG_E2)
    asm.fadd_d(1, 0, 1)
    asm.fdiv_d(0, 0, 1)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re6")

    emit_write_literal(asm, "lbl_it", b"ITERS=")
    _ld_s(asm, 0, S_ITERS)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_re7")

    emit_write_literal(asm, "lbl_conv", b"CONVERGED=")
    _ld_s(asm, 0, S_CONVERGED)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_re8")

    # BETA_0..K-1
    asm.movz(23, 0)
    asm.label("_re_pbeta")
    asm.cmp(23, 19)
    asm.b_cond("hs", "_re_pse_init")
    emit_write_literal(asm, "lbl_beta", b"BETA_")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_eq0", b"=")
    _ld_s(asm, 9, S_THETA)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re9")
    asm.add_imm(23, 23, 1)
    asm.b("_re_pbeta")

    # SE_0..K (with SE_K = 2 * sqrt(vce[K, K]))
    asm.label("_re_pse_init")
    asm.movz(23, 0)
    asm.label("_re_pse")
    asm.cmp(23, 20)
    asm.b_cond("hs", "_re_ret")
    emit_write_literal(asm, "lbl_se", b"SE_")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_eq1", b"=")
    _ld_s(asm, 9, S_VCE)
    asm.mul(10, 23, 20)
    asm.add(10, 10, 23)
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.ldr_d_lit(1, "k_zero")
    asm.fmax_d(0, 0, 1)
    asm.fsqrt_d(0, 0)
    asm.cmp(23, 19)
    asm.b_cond("ne", "_re_pse_pr")
    asm.ldr_d_lit(1, "k_two")
    asm.fmul_d(0, 0, 1)
    asm.label("_re_pse_pr")
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_re10")
    asm.add_imm(23, 23, 1)
    asm.b("_re_pse")

    asm.label("_re_ret")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_compute_fd_neg_hess(asm: Arm64Asm) -> None:
    """Compute central-diff negative Hessian S_NEG_HESS of dim S_DIM at S_THETA."""
    asm.label("_compute_fd_neg_hess")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)

    _ld_s(asm, 19, S_DIM)
    _ld_s(asm, 20, S_NEG_HESS)
    asm.mul(1, 19, 19)
    _emit_zero_f64_buf(asm, 20, 1, "fdnh_z")

    asm.movz(21, 0)  # col
    asm.label("_fdnh_col")
    asm.cmp(21, 19)
    asm.b_cond("hs", "_fdnh_sym")

    _ld_s(asm, 9, S_THETA)
    _ld_s(asm, 10, S_TP)
    _ld_s(asm, 11, S_TM)
    asm.movz(12, 0)
    asm.label("_fdnh_cpy")
    asm.cmp(12, 19)
    asm.b_cond("hs", "_fdnh_pert")
    asm.ldr_d_reg_lsl3(0, 9, 12)
    asm.str_d_reg_lsl3(0, 10, 12)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_fdnh_cpy")

    asm.label("_fdnh_pert")
    asm.ldr_d_reg_lsl3(0, 9, 21)
    asm.fabs_d(0, 0)
    asm.ldr_d_lit(1, "k_one")
    asm.fadd_d(0, 0, 1)
    asm.ldr_d_lit(1, "k_hc_eps")
    asm.fmul_d(8, 0, 1)  # hc

    asm.ldr_d_reg_lsl3(0, 10, 21)
    asm.fadd_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 10, 21)
    asm.ldr_d_reg_lsl3(0, 11, 21)
    asm.fsub_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 11, 21)

    _ld_s(asm, 0, S_TP)
    _ld_s(asm, 1, S_U_MODES)
    _ld_s(asm, 2, S_GP)
    asm.movz(3, 1)
    asm.bl("_eval_re_all")

    _ld_s(asm, 0, S_TM)
    _ld_s(asm, 1, S_U_MODES)
    _ld_s(asm, 2, S_GM)
    asm.movz(3, 1)
    asm.bl("_eval_re_all")

    _ld_s(asm, 9, S_GP)
    _ld_s(asm, 10, S_GM)
    asm.ldr_d_lit(1, "k_two")
    asm.fmul_d(9, 1, 8)  # 2 * hc
    asm.movz(22, 0)  # row
    asm.label("_fdnh_row")
    asm.cmp(22, 19)
    asm.b_cond("hs", "_fdnh_col_next")
    asm.ldr_d_reg_lsl3(0, 9, 22)
    asm.ldr_d_reg_lsl3(1, 10, 22)
    asm.fsub_d(0, 1, 0)  # -(gp - gm)
    asm.fdiv_d(0, 0, 9)
    asm.mul(11, 22, 19)
    asm.add(11, 11, 21)
    asm.str_d_reg_lsl3(0, 20, 11)
    asm.add_imm(22, 22, 1)
    asm.b("_fdnh_row")

    asm.label("_fdnh_col_next")
    asm.add_imm(21, 21, 1)
    asm.b("_fdnh_col")

    asm.label("_fdnh_sym")
    asm.ldr_d_lit(2, "k_half")
    asm.movz(9, 0)
    asm.label("_fdnh_sr")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_fdnh_done")
    asm.add_imm(10, 9, 1)
    asm.label("_fdnh_sc")
    asm.cmp(10, 19)
    asm.b_cond("hs", "_fdnh_sr_next")
    asm.mul(11, 9, 19)
    asm.add(11, 11, 10)
    asm.mul(12, 10, 19)
    asm.add(12, 12, 9)
    asm.ldr_d_reg_lsl3(0, 20, 11)
    asm.ldr_d_reg_lsl3(1, 20, 12)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 20, 11)
    asm.str_d_reg_lsl3(0, 20, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_fdnh_sc")
    asm.label("_fdnh_sr_next")
    asm.add_imm(9, 9, 1)
    asm.b("_fdnh_sr")

    asm.label("_fdnh_done")
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_clogit_subroutines(asm: Arm64Asm) -> None:
    """Mode 1: Chamberlain Conditional FE Logit via log-space Krailo-Pike DP + tangent Hessian."""
    # _clogit_panel(X0=xp, X1=yp, X2=t_len, X3=k_sum, X4=beta, X5=need_hess) -> D0=ll
    # Writes score to S_FE_SC_I and hess to S_FE_HS_I
    L_XP = 0
    L_YP = 8
    L_TLEN = 16
    L_KSUM = 24
    L_BETA = 32
    L_NEEDH = 40
    L_STRIDE = 48
    L_LOGR = 56
    L_LL = 64
    L_DLOGR = 72
    L_COL = 80
    LOC_FE = 96

    asm.label("_clogit_panel")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 29, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.stp_d_pre(10, 11, SP, -16)
    asm.sub_imm(SP, SP, LOC_FE)
    asm.mov(27, SP)

    asm.str(0, 27, L_XP)
    asm.str(1, 27, L_YP)
    asm.str(2, 27, L_TLEN)
    asm.str(3, 27, L_KSUM)
    asm.str(4, 27, L_BETA)
    asm.str(5, 27, L_NEEDH)
    asm.add_imm(9, 3, 1)
    asm.str(9, 27, L_STRIDE)

    _ld_s(asm, 19, S_K)
    asm.mov(20, 2)  # t_len
    asm.mov(21, 3)  # k_sum
    asm.mov(22, 9)  # stride = k_sum + 1

    # Compute eta[t] = dot(xp[t], beta) and eta_max
    _ld_s(asm, 23, S_FE_ETA)
    asm.ldr_d_lit(8, "k_neg_inf")
    asm.movz(24, 0)
    asm.label("_cp_eta")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_cp_shift")
    asm.ldr(9, 27, L_XP)
    asm.mul(10, 24, 19)
    asm.add(0, 9, 10, shift_lsl=3)
    asm.ldr(1, 27, L_BETA)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 23, 24)
    asm.fmax_d(8, 8, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_cp_eta")

    asm.label("_cp_shift")
    asm.movz(9, 0)
    asm.label("_cp_sh_l")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_cp_dp_init")
    asm.ldr_d_reg_lsl3(0, 23, 9)
    asm.fsub_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_cp_sh_l")

    # Initialize f_dp and b_dp to -inf
    asm.label("_cp_dp_init")
    asm.add_imm(9, 20, 1)
    asm.mul(9, 9, 22)
    _ld_s(asm, 10, S_FE_FDP)
    _ld_s(asm, 11, S_FE_BDP)
    asm.ldr_d_lit(0, "k_neg_inf")
    asm.movz(12, 0)
    asm.label("_cp_inf_l")
    asm.cmp(12, 9)
    asm.b_cond("hs", "_cp_fdp_start")
    asm.str_d_reg_lsl3(0, 10, 12)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_cp_inf_l")

    # Forward DP
    asm.label("_cp_fdp_start")
    asm.ldr_d_lit(0, "k_zero")
    asm.str_d(0, 10, 0)  # f_dp[0] = 0.0
    asm.movz(24, 0)  # t = 0..t_len-1
    asm.label("_cp_ft")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_cp_fdp_done")
    asm.add_imm(9, 24, 1)
    asm.mul(11, 9, 22)
    asm.ldr_d_lit(0, "k_zero")
    asm.str_d_reg_lsl3(0, 10, 11)  # f_dp[(t+1)*stride] = 0.0
    # max_s = min(t+1, k_sum)
    asm.cmp(9, 21)
    asm.b_cond("ls", "_cp_fms_ok")
    asm.mov(9, 21)
    asm.label("_cp_fms_ok")
    asm.mov(25, 9)  # max_s
    asm.ldr_d_reg_lsl3(8, 23, 24)  # et
    asm.movz(26, 1)  # s = 1..max_s
    asm.label("_cp_fs")
    asm.cmp(26, 25)
    asm.b_cond("hi", "_cp_ft_next")
    asm.mul(12, 24, 22)
    asm.add(13, 12, 26)
    asm.ldr_d_reg_lsl3(0, 10, 13)
    asm.sub_imm(13, 13, 1)
    asm.ldr_d_reg_lsl3(1, 10, 13)
    asm.fadd_d(1, 1, 8)
    asm.bl("_log_add_exp_d")
    asm.add_imm(14, 24, 1)
    asm.mul(14, 14, 22)
    asm.add(14, 14, 26)
    asm.str_d_reg_lsl3(0, 10, 14)
    asm.add_imm(26, 26, 1)
    asm.b("_cp_fs")
    asm.label("_cp_ft_next")
    asm.add_imm(24, 24, 1)
    asm.b("_cp_ft")

    asm.label("_cp_fdp_done")
    asm.mul(9, 20, 22)
    asm.add(9, 9, 21)
    asm.ldr_d_reg_lsl3(8, 10, 9)  # log_r
    asm.str_d(8, 27, L_LOGR)

    # ll = sum_t y_t * eta_s[t] - log_r
    asm.ldr(11, 27, L_YP)
    asm.ldr_d_lit(9, "k_zero")
    asm.movz(12, 0)
    asm.label("_cp_sye")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_cp_sye_done")
    asm.ldr_d_reg_lsl3(0, 11, 12)
    asm.ldr_d_reg_lsl3(1, 23, 12)
    asm.fmadd_d(9, 0, 1, 9)
    asm.add_imm(12, 12, 1)
    asm.b("_cp_sye")
    asm.label("_cp_sye_done")
    asm.fsub_d(9, 9, 8)
    asm.str_d(9, 27, L_LL)

    # Backward DP
    _ld_s(asm, 10, S_FE_BDP)
    asm.mul(9, 20, 22)
    asm.ldr_d_lit(0, "k_zero")
    asm.str_d_reg_lsl3(0, 10, 9)
    asm.mov(24, 20)  # tt = t_len..1
    asm.label("_cp_bt")
    asm.cbz(24, "_cp_bdp_done")
    asm.sub_imm(24, 24, 1)  # t = tt - 1
    asm.mul(11, 24, 22)
    asm.ldr_d_lit(0, "k_zero")
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.sub(9, 20, 24)
    asm.cmp(9, 21)
    asm.b_cond("ls", "_cp_bms_ok")
    asm.mov(9, 21)
    asm.label("_cp_bms_ok")
    asm.mov(25, 9)
    asm.ldr_d_reg_lsl3(8, 23, 24)  # et
    asm.movz(26, 1)
    asm.label("_cp_bs")
    asm.cmp(26, 25)
    asm.b_cond("hi", "_cp_bt")
    asm.add_imm(12, 24, 1)
    asm.mul(12, 12, 22)
    asm.add(13, 12, 26)
    asm.ldr_d_reg_lsl3(0, 10, 13)
    asm.sub_imm(13, 13, 1)
    asm.ldr_d_reg_lsl3(1, 10, 13)
    asm.fadd_d(1, 1, 8)
    asm.bl("_log_add_exp_d")
    asm.mul(14, 24, 22)
    asm.add(14, 14, 26)
    asm.str_d_reg_lsl3(0, 10, 14)
    asm.add_imm(26, 26, 1)
    asm.b("_cp_bs")

    # Compute l_t and p_t
    asm.label("_cp_bdp_done")
    _ld_s(asm, 10, S_FE_FDP)
    _ld_s(asm, 11, S_FE_BDP)
    asm.movz(24, 0)  # t
    asm.label("_cp_pt_t")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_cp_score")
    asm.ldr_d_lit(8, "k_neg_inf")  # lt
    asm.movz(25, 0)  # s = 0..k_sum-1
    asm.label("_cp_pt_s")
    asm.cmp(25, 21)
    asm.b_cond("hs", "_cp_pt_store")
    asm.mul(12, 24, 22)
    asm.add(12, 12, 25)
    asm.ldr_d_reg_lsl3(0, 10, 12)  # ft
    asm.add_imm(13, 24, 1)
    asm.mul(13, 13, 22)
    asm.sub(14, 21, 25)
    asm.sub_imm(14, 14, 1)
    asm.add(13, 13, 14)
    asm.ldr_d_reg_lsl3(1, 11, 13)  # bt
    asm.ldr_d_lit(2, "k_neg_inf")
    asm.fcmp_d(0, 2)
    asm.b_cond("eq", "_cp_pt_s_next")
    asm.fcmp_d(1, 2)
    asm.b_cond("eq", "_cp_pt_s_next")
    asm.fadd_d(1, 0, 1)
    asm.fmov_d(0, 8)
    asm.bl("_log_add_exp_d")
    asm.fmov_d(8, 0)
    asm.label("_cp_pt_s_next")
    asm.add_imm(25, 25, 1)
    asm.b("_cp_pt_s")

    asm.label("_cp_pt_store")
    _ld_s(asm, 12, S_FE_LT)
    asm.str_d_reg_lsl3(8, 12, 24)
    _ld_s(asm, 13, S_FE_PT)
    asm.ldr_d_lit(2, "k_neg_inf")
    asm.fcmp_d(8, 2)
    asm.b_cond("ne", "_cp_pt_exp")
    asm.ldr_d_lit(0, "k_zero")
    asm.b("_cp_pt_w")
    asm.label("_cp_pt_exp")
    asm.ldr_d_reg_lsl3(0, 23, 24)
    asm.fadd_d(0, 0, 8)
    asm.ldr_d(1, 27, L_LOGR)
    asm.fsub_d(0, 0, 1)
    asm.bl("_exp_d")
    asm.label("_cp_pt_w")
    asm.str_d_reg_lsl3(0, 13, 24)
    asm.add_imm(24, 24, 1)
    asm.b("_cp_pt_t")

    # Score = sum_t (y_t - p_t) * x_t
    asm.label("_cp_score")
    _ld_s(asm, 0, S_FE_SC_I)
    asm.mov(1, 19)
    _emit_zero_f64_buf(asm, 0, 1, "fesc_z")
    asm.ldr(9, 27, L_XP)
    asm.ldr(10, 27, L_YP)
    _ld_s(asm, 11, S_FE_PT)
    _ld_s(asm, 12, S_FE_SC_I)
    asm.movz(13, 0)  # t
    asm.label("_cp_sc_t")
    asm.cmp(13, 20)
    asm.b_cond("hs", "_cp_hess_chk")
    asm.ldr_d_reg_lsl3(0, 10, 13)
    asm.ldr_d_reg_lsl3(1, 11, 13)
    asm.fsub_d(0, 0, 1)  # diff
    asm.mul(14, 13, 19)
    asm.movz(15, 0)
    asm.label("_cp_sc_j")
    asm.cmp(15, 19)
    asm.b_cond("hs", "_cp_sc_t_next")
    asm.add(16, 14, 15)
    asm.ldr_d_reg_lsl3(1, 9, 16)
    asm.ldr_d_reg_lsl3(2, 12, 15)
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 12, 15)
    asm.add_imm(15, 15, 1)
    asm.b("_cp_sc_j")
    asm.label("_cp_sc_t_next")
    asm.add_imm(13, 13, 1)
    asm.b("_cp_sc_t")

    # Hessian if need_hess != 0
    asm.label("_cp_hess_chk")
    asm.ldr(0, 27, L_NEEDH)
    asm.cbz(0, "_cp_done")

    _ld_s(asm, 0, S_FE_HS_I)
    asm.mul(1, 19, 19)
    _emit_zero_f64_buf(asm, 0, 1, "fehs_z")

    asm.movz(24, 0)  # col = 0..K-1
    asm.str(24, 27, L_COL)

    asm.label("_cp_hcol")
    asm.ldr(24, 27, L_COL)
    asm.cmp(24, 19)
    asm.b_cond("hs", "_cp_hsym")

    asm.add_imm(1, 20, 1)
    asm.mul(1, 1, 22)
    _ld_s(asm, 0, S_FE_DF)
    asm.stp_pre(1, 2, SP, -16)
    _emit_zero_f64_buf(asm, 0, 1, "fedf_z")
    asm.ldp_post(1, 2, SP, 16)
    _ld_s(asm, 0, S_FE_DB)
    _emit_zero_f64_buf(asm, 0, 1, "fedb_z")

    # Forward tangent df
    asm.movz(25, 0)  # t
    asm.label("_cp_dft")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_cp_db_init")
    asm.add_imm(9, 25, 1)
    asm.cmp(9, 21)
    asm.b_cond("ls", "_cp_dfms")
    asm.mov(9, 21)
    asm.label("_cp_dfms")
    asm.mov(26, 9)  # max_s
    asm.ldr_d_reg_lsl3(8, 23, 25)  # et
    asm.ldr(10, 27, L_XP)
    asm.mul(11, 25, 19)
    asm.add(11, 11, 24)
    asm.ldr_d_reg_lsl3(9, 10, 11)  # d9 = vt

    asm.movz(15, 1)  # s = 1..max_s (preserve X15 across _exp_d! _exp_2d preserves ALL GP!)
    asm.label("_cp_dfs")
    asm.cmp(15, 26)
    asm.b_cond("hi", "_cp_dft_next")
    _ld_s(asm, 10, S_FE_FDP)
    asm.add_imm(11, 25, 1)
    asm.mul(11, 11, 22)
    asm.add(11, 11, 15)
    asm.ldr_d_reg_lsl3(10, 10, 11)  # d10 = m
    asm.ldr_d_lit(1, "k_neg_inf")
    asm.fcmp_d(10, 1)
    asm.b_cond("eq", "_cp_dfs_next")

    asm.mul(12, 25, 22)
    asm.add(12, 12, 15)
    asm.ldr_d_reg_lsl3(0, 10, 12)  # a
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_cp_df_wa0")
    asm.fsub_d(0, 0, 10)
    asm.bl("_exp_d")
    asm.b("_cp_df_wa_ok")
    asm.label("_cp_df_wa0")
    asm.ldr_d_lit(0, "k_zero")
    asm.label("_cp_df_wa_ok")
    asm.fmov_d(11, 0)  # d11 = wa

    _ld_s(asm, 10, S_FE_FDP)
    asm.sub_imm(12, 12, 1)
    asm.ldr_d_reg_lsl3(0, 10, 12)
    asm.ldr_d_lit(1, "k_neg_inf")
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_cp_df_wb0")
    asm.fadd_d(0, 0, 8)
    asm.fsub_d(0, 0, 10)
    asm.bl("_exp_d")
    asm.b("_cp_df_wb_ok")
    asm.label("_cp_df_wb0")
    asm.ldr_d_lit(0, "k_zero")
    asm.label("_cp_df_wb_ok")
    # df[(t+1), s] = wa * df[t, s] + wb * (df[t, s-1] + vt)
    _ld_s(asm, 13, S_FE_DF)
    asm.mul(14, 25, 22)
    asm.add(14, 14, 15)
    asm.ldr_d_reg_lsl3(1, 13, 14)
    asm.sub_imm(14, 14, 1)
    asm.ldr_d_reg_lsl3(2, 13, 14)
    asm.fadd_d(2, 2, 9)
    asm.fmul_d(1, 11, 1)
    asm.fmadd_d(1, 0, 2, 1)
    asm.add_imm(14, 25, 1)
    asm.mul(14, 14, 22)
    asm.add(14, 14, 15)
    asm.str_d_reg_lsl3(1, 13, 14)

    asm.label("_cp_dfs_next")
    asm.add_imm(15, 15, 1)
    asm.b("_cp_dfs")
    asm.label("_cp_dft_next")
    asm.add_imm(25, 25, 1)
    asm.b("_cp_dft")

    # Backward tangent db
    asm.label("_cp_db_init")
    asm.mov(25, 20)  # tt = t_len..1
    asm.label("_cp_dbt")
    asm.cbz(25, "_cp_dlt_init")
    asm.sub_imm(25, 25, 1)
    asm.sub(9, 20, 25)
    asm.cmp(9, 21)
    asm.b_cond("ls", "_cp_dbms")
    asm.mov(9, 21)
    asm.label("_cp_dbms")
    asm.mov(26, 9)
    asm.ldr_d_reg_lsl3(8, 23, 25)
    asm.ldr(10, 27, L_XP)
    asm.mul(11, 25, 19)
    asm.add(11, 11, 24)
    asm.ldr_d_reg_lsl3(9, 10, 11)  # vt

    asm.movz(15, 1)
    asm.label("_cp_dbs")
    asm.cmp(15, 26)
    asm.b_cond("hi", "_cp_dbt")
    _ld_s(asm, 10, S_FE_BDP)
    asm.mul(11, 25, 22)
    asm.add(11, 11, 15)
    asm.ldr_d_reg_lsl3(10, 10, 11)  # m
    asm.ldr_d_lit(1, "k_neg_inf")
    asm.fcmp_d(10, 1)
    asm.b_cond("eq", "_cp_dbs_next")

    asm.add_imm(12, 25, 1)
    asm.mul(12, 12, 22)
    asm.add(12, 12, 15)
    asm.ldr_d_reg_lsl3(0, 10, 12)  # a
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_cp_db_wa0")
    asm.fsub_d(0, 0, 10)
    asm.bl("_exp_d")
    asm.b("_cp_db_wa_ok")
    asm.label("_cp_db_wa0")
    asm.ldr_d_lit(0, "k_zero")
    asm.label("_cp_db_wa_ok")
    asm.fmov_d(11, 0)

    _ld_s(asm, 10, S_FE_BDP)
    asm.sub_imm(12, 12, 1)
    asm.ldr_d_reg_lsl3(0, 10, 12)
    asm.ldr_d_lit(1, "k_neg_inf")
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_cp_db_wb0")
    asm.fadd_d(0, 0, 8)
    asm.fsub_d(0, 0, 10)
    asm.bl("_exp_d")
    asm.b("_cp_db_wb_ok")
    asm.label("_cp_db_wb0")
    asm.ldr_d_lit(0, "k_zero")
    asm.label("_cp_db_wb_ok")
    _ld_s(asm, 13, S_FE_DB)
    asm.add_imm(14, 25, 1)
    asm.mul(14, 14, 22)
    asm.add(14, 14, 15)
    asm.ldr_d_reg_lsl3(1, 13, 14)
    asm.sub_imm(14, 14, 1)
    asm.ldr_d_reg_lsl3(2, 13, 14)
    asm.fadd_d(2, 2, 9)
    asm.fmul_d(1, 11, 1)
    asm.fmadd_d(1, 0, 2, 1)
    asm.mul(14, 25, 22)
    asm.add(14, 14, 15)
    asm.str_d_reg_lsl3(1, 13, 14)

    asm.label("_cp_dbs_next")
    asm.add_imm(15, 15, 1)
    asm.b("_cp_dbs")

    # Accumulate Hessian column `col = X24`
    asm.label("_cp_dlt_init")
    _ld_s(asm, 10, S_FE_DF)
    asm.mul(11, 20, 22)
    asm.add(11, 11, 21)
    asm.ldr_d_reg_lsl3(0, 10, 11)
    asm.str_d(0, 27, L_DLOGR)

    asm.movz(25, 0)  # t
    asm.label("_cp_ht")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_cp_hcol_next")
    _ld_s(asm, 10, S_FE_LT)
    asm.ldr_d_reg_lsl3(8, 10, 25)  # lt
    asm.ldr_d_lit(1, "k_neg_inf")
    asm.fcmp_d(8, 1)
    asm.b_cond("eq", "_cp_ht_next")

    asm.ldr_d_lit(9, "k_zero")  # dlt
    asm.movz(26, 0)  # s
    asm.label("_cp_hs")
    asm.cmp(26, 21)
    asm.b_cond("hs", "_cp_hs_done")
    _ld_s(asm, 10, S_FE_FDP)
    _ld_s(asm, 11, S_FE_BDP)
    asm.mul(12, 25, 22)
    asm.add(12, 12, 26)
    asm.ldr_d_reg_lsl3(0, 10, 12)
    asm.add_imm(13, 25, 1)
    asm.mul(13, 13, 22)
    asm.sub(14, 21, 26)
    asm.sub_imm(14, 14, 1)
    asm.add(13, 13, 14)
    asm.ldr_d_reg_lsl3(1, 11, 13)
    asm.ldr_d_lit(2, "k_neg_inf")
    asm.fcmp_d(0, 2)
    asm.b_cond("eq", "_cp_hs_next")
    asm.fcmp_d(1, 2)
    asm.b_cond("eq", "_cp_hs_next")
    asm.fadd_d(0, 0, 1)
    asm.fsub_d(0, 0, 8)
    asm.bl("_exp_d")
    _ld_s(asm, 10, S_FE_DF)
    _ld_s(asm, 11, S_FE_DB)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.ldr_d_reg_lsl3(2, 11, 13)
    asm.fadd_d(1, 1, 2)
    asm.fmadd_d(9, 0, 1, 9)
    asm.label("_cp_hs_next")
    asm.add_imm(26, 26, 1)
    asm.b("_cp_hs")

    asm.label("_cp_hs_done")
    asm.ldr(10, 27, L_XP)
    asm.mul(11, 25, 19)
    asm.add(12, 11, 24)
    asm.ldr_d_reg_lsl3(0, 10, 12)  # vt
    asm.fadd_d(0, 0, 9)
    asm.ldr_d(1, 27, L_DLOGR)
    asm.fsub_d(0, 0, 1)
    _ld_s(asm, 13, S_FE_PT)
    asm.ldr_d_reg_lsl3(1, 13, 25)
    asm.fmul_d(0, 0, 1)  # dp_t
    _ld_s(asm, 14, S_FE_HS_I)
    asm.movz(15, 0)  # r
    asm.label("_cp_hr")
    asm.cmp(15, 19)
    asm.b_cond("hs", "_cp_ht_next")
    asm.add(12, 11, 15)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.mul(13, 15, 19)
    asm.add(13, 13, 24)
    asm.ldr_d_reg_lsl3(2, 14, 13)
    asm.fmadd_d(2, 1, 0, 2)
    asm.str_d_reg_lsl3(2, 14, 13)
    asm.add_imm(15, 15, 1)
    asm.b("_cp_hr")

    asm.label("_cp_ht_next")
    asm.add_imm(25, 25, 1)
    asm.b("_cp_ht")

    asm.label("_cp_hcol_next")
    asm.ldr(24, 27, L_COL)
    asm.add_imm(24, 24, 1)
    asm.str(24, 27, L_COL)
    asm.b("_cp_hcol")

    asm.label("_cp_hsym")
    _ld_s(asm, 10, S_FE_HS_I)
    asm.ldr_d_lit(2, "k_half")
    asm.movz(11, 0)
    asm.label("_cp_hsr")
    asm.cmp(11, 19)
    asm.b_cond("hs", "_cp_done")
    asm.add_imm(12, 11, 1)
    asm.label("_cp_hsc")
    asm.cmp(12, 19)
    asm.b_cond("hs", "_cp_hsr_next")
    asm.mul(13, 11, 19)
    asm.add(13, 13, 12)
    asm.mul(14, 12, 19)
    asm.add(14, 14, 11)
    asm.ldr_d_reg_lsl3(0, 10, 13)
    asm.ldr_d_reg_lsl3(1, 10, 14)
    asm.fadd_d(0, 0, 1)
    asm.fmul_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 10, 13)
    asm.str_d_reg_lsl3(0, 10, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_cp_hsc")
    asm.label("_cp_hsr_next")
    asm.add_imm(11, 11, 1)
    asm.b("_cp_hsr")

    asm.label("_cp_done")
    asm.ldr_d(0, 27, L_LL)
    asm.add_imm(SP, SP, LOC_FE)
    asm.ldp_d_post(10, 11, SP, 16)
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(27, 29, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _eval_fe_all(X0=beta, X1=need_hess) -> D0=ll
    asm.label("_eval_fe_all")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_d_pre(8, 9, SP, -16)
    asm.mov(19, 0)  # beta
    asm.mov(20, 1)  # need_hess
    _ld_s(asm, 21, S_K)

    _ld_s(asm, 0, S_GRAD)
    asm.mov(1, 21)
    _emit_zero_f64_buf(asm, 0, 1, "fe_g")
    asm.cbz(20, "_efa_nozh")
    _ld_s(asm, 0, S_NEG_HESS)
    asm.mul(1, 21, 21)
    _emit_zero_f64_buf(asm, 0, 1, "fe_h")
    asm.label("_efa_nozh")

    asm.movz(9, 0)
    _st_s(asm, 9, S_N_USED)
    _st_s(asm, 9, S_G_USED)
    asm.ldr_d_lit(8, "k_zero")  # total_ll

    asm.movz(22, 0)  # g
    asm.label("_efa_loop")
    _ld_s(asm, 9, S_G)
    asm.cmp(22, 9)
    asm.b_cond("hs", "_efa_done")

    _ld_s(asm, 10, S_IN_OFFSETS)
    asm.ldr_reg_lsl3(11, 10, 22)
    asm.add_imm(12, 22, 1)
    asm.ldr_reg_lsl3(12, 10, 12)
    asm.sub(23, 12, 11)  # t_len

    _ld_s(asm, 13, S_IN_Y)
    asm.ldr_d_lit(1, "k_half")
    asm.movz(24, 0)  # k_sum
    asm.mov(14, 11)
    asm.label("_efa_ksum")
    asm.cmp(14, 12)
    asm.b_cond("hs", "_efa_kchk")
    asm.ldr_d_reg_lsl3(0, 13, 14)
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_efa_ks_n")
    asm.add_imm(24, 24, 1)
    asm.label("_efa_ks_n")
    asm.add_imm(14, 14, 1)
    asm.b("_efa_ksum")

    asm.label("_efa_kchk")
    asm.cbz(24, "_efa_next")
    asm.cmp(24, 23)
    asm.b_cond("eq", "_efa_next")

    _ld_s(asm, 9, S_N_USED)
    asm.add(9, 9, 23)
    _st_s(asm, 9, S_N_USED)
    _ld_s(asm, 9, S_G_USED)
    asm.add_imm(9, 9, 1)
    _st_s(asm, 9, S_G_USED)

    _ld_s(asm, 9, S_IN_X)
    asm.mul(14, 11, 21)
    asm.add(0, 9, 14, shift_lsl=3)
    asm.add(1, 13, 11, shift_lsl=3)
    asm.mov(2, 23)
    asm.mov(3, 24)
    asm.mov(4, 19)
    asm.mov(5, 20)
    asm.bl("_clogit_panel")
    asm.fadd_d(8, 8, 0)

    _ld_s(asm, 9, S_FE_SC_I)
    _ld_s(asm, 10, S_GRAD)
    asm.movz(11, 0)
    asm.label("_efa_addg")
    asm.cmp(11, 21)
    asm.b_cond("hs", "_efa_addh_chk")
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_efa_addg")

    asm.label("_efa_addh_chk")
    asm.cbz(20, "_efa_next")
    _ld_s(asm, 9, S_FE_HS_I)
    _ld_s(asm, 10, S_NEG_HESS)
    asm.mul(12, 21, 21)
    asm.movz(11, 0)
    asm.label("_efa_addh")
    asm.cmp(11, 12)
    asm.b_cond("hs", "_efa_next")
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_efa_addh")

    asm.label("_efa_next")
    asm.add_imm(22, 22, 1)
    asm.b("_efa_loop")

    asm.label("_efa_done")
    asm.fmov_d(0, 8)
    asm.ldp_d_post(8, 9, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _run_fe: Chamberlain FE Newton-Raphson driver
    asm.label("_run_fe")
    asm.stp_pre(FP, LR, SP, -16)
    _ld_s(asm, 19, S_K)
    _ld_s(asm, 0, S_THETA)
    _emit_zero_f64_buf(asm, 0, 19, "fe_b0")

    _ld_s(asm, 0, S_THETA)
    asm.movz(1, 1)
    asm.bl("_eval_fe_all")
    _st_sd(asm, 0, S_LL)
    _st_sd(asm, 0, S_LL_NULL)

    _ld_s(asm, 0, S_GRAD)
    asm.mov(1, 19)
    asm.bl("_max_abs_vec")
    _ld_sd(asm, 1, S_TOL)
    asm.fcmp_d(0, 1)
    asm.movz(21, 0)
    asm.b_cond("hi", "_fe_notc0")
    asm.movz(21, 1)
    asm.label("_fe_notc0")
    asm.movz(22, 0)

    asm.label("_fe_loop")
    asm.cbnz(21, "_fe_done")
    _ld_s(asm, 9, S_MAX_ITER)
    asm.cmp(22, 9)
    asm.b_cond("hs", "_fe_done")
    asm.add_imm(22, 22, 1)

    _ld_s(asm, 0, S_NEG_HESS)
    _ld_s(asm, 1, S_GRAD)
    asm.mov(2, 19)
    _ld_s(asm, 3, S_DIR)
    asm.bl("_solve_linear")
    asm.cbnz(0, "_fe_done")

    _ld_s(asm, 0, S_GRAD)
    _ld_s(asm, 1, S_DIR)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    _st_sd(asm, 0, S_SLOPE)

    asm.ldr_d_lit(8, "k_one")
    asm.movz(23, 0)
    asm.label("_fe_ls")
    asm.ldr_d_lit(1, "k_alpha_min")
    asm.fcmp_d(8, 1)
    asm.b_cond("lt", "_fe_ls_end")
    _ld_s(asm, 9, S_THETA)
    _ld_s(asm, 10, S_DIR)
    _ld_s(asm, 11, S_CAND)
    asm.movz(12, 0)
    asm.label("_fe_cand")
    asm.cmp(12, 19)
    asm.b_cond("hs", "_fe_ceval")
    asm.ldr_d_reg_lsl3(0, 9, 12)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.fmadd_d(0, 8, 1, 0)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_fe_cand")
    asm.label("_fe_ceval")
    _ld_s(asm, 0, S_CAND)
    asm.movz(1, 0)
    asm.bl("_eval_fe_all")
    _ld_sd(asm, 1, S_LL)
    _ld_sd(asm, 2, S_SLOPE)
    asm.ldr_d_lit(3, "k_armijo")
    asm.fmul_d(3, 3, 8)
    asm.fmul_d(3, 3, 2)
    asm.fadd_d(1, 1, 3)
    asm.ldr_d_lit(4, "k_eps_ll")
    asm.fsub_d(1, 1, 4)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_fe_accept")
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(8, 8, 1)
    asm.b("_fe_ls")

    asm.label("_fe_accept")
    _st_sd(asm, 0, S_LL)
    _ld_s(asm, 9, S_CAND)
    _ld_s(asm, 10, S_THETA)
    asm.movz(11, 0)
    asm.label("_fe_cpy")
    asm.cmp(11, 19)
    asm.b_cond("hs", "_fe_re_eval")
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.b("_fe_cpy")

    asm.label("_fe_re_eval")
    _ld_s(asm, 0, S_THETA)
    asm.movz(1, 1)
    asm.bl("_eval_fe_all")

    _ld_s(asm, 0, S_GRAD)
    asm.mov(1, 19)
    asm.bl("_max_abs_vec")
    _ld_sd(asm, 1, S_TOL)
    asm.fcmp_d(0, 1)
    asm.b_cond("hi", "_fe_chk_s")
    asm.movz(21, 1)
    asm.b("_fe_loop")
    asm.label("_fe_chk_s")
    _ld_s(asm, 0, S_DIR)
    asm.mov(1, 19)
    asm.bl("_max_abs_vec")
    asm.fmul_d(0, 0, 8)
    _ld_sd(asm, 1, S_TOL)
    asm.ldr_d_lit(2, "k_tol_step_scale")
    asm.fmul_d(1, 1, 2)
    asm.fcmp_d(0, 1)
    asm.b_cond("hi", "_fe_loop")
    asm.movz(21, 1)
    asm.b("_fe_loop")

    asm.label("_fe_ls_end")
    asm.label("_fe_done")
    _st_s(asm, 22, S_ITERS)
    _st_s(asm, 21, S_CONVERGED)
    _ld_s(asm, 0, S_NEG_HESS)
    asm.mov(1, 19)
    _ld_s(asm, 2, S_VCE)
    asm.bl("_invert_mat")

    emit_write_literal(asm, "lbl_fe_mode", b"MODE=1\nLL=")
    _ld_sd(asm, 0, S_LL)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_fe0")

    emit_write_literal(asm, "lbl_fe_lln", b"LL_NULL=")
    _ld_sd(asm, 0, S_LL_NULL)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_fe1")

    emit_write_literal(asm, "lbl_fe_pr2", b"PSEUDO_R2=")
    _ld_sd(asm, 0, S_LL)
    _ld_sd(asm, 1, S_LL_NULL)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_lit(2, "k_one")
    asm.fsub_d(0, 2, 0)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_fe2")

    emit_write_literal(asm, "lbl_fe_lr", b"LR_CHI2=")
    _ld_sd(asm, 0, S_LL)
    _ld_sd(asm, 1, S_LL_NULL)
    asm.fsub_d(0, 0, 1)
    asm.ldr_d_lit(2, "k_two")
    asm.fmul_d(0, 0, 2)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_fe3")

    emit_write_literal(asm, "lbl_fe_nu", b"N_USED=")
    _ld_s(asm, 0, S_N_USED)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_fe4")

    emit_write_literal(asm, "lbl_fe_gu", b"G_USED=")
    _ld_s(asm, 0, S_G_USED)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_fe5")

    emit_write_literal(asm, "lbl_fe_it", b"ITERS=")
    _ld_s(asm, 0, S_ITERS)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_fe6")

    emit_write_literal(asm, "lbl_fe_cv", b"CONVERGED=")
    _ld_s(asm, 0, S_CONVERGED)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_fe7")

    asm.movz(23, 0)
    asm.label("_fe_pb")
    asm.cmp(23, 19)
    asm.b_cond("hs", "_fe_pse_init")
    emit_write_literal(asm, "lbl_fe_b", b"BETA_")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_fe_eq0", b"=")
    _ld_s(asm, 9, S_THETA)
    asm.ldr_d_reg_lsl3(0, 9, 23)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_fe8")
    asm.add_imm(23, 23, 1)
    asm.b("_fe_pb")

    asm.label("_fe_pse_init")
    asm.movz(23, 0)
    asm.label("_fe_pse")
    asm.cmp(23, 19)
    asm.b_cond("hs", "_fe_ret")
    emit_write_literal(asm, "lbl_fe_se", b"SE_")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_fe_eq1", b"=")
    _ld_s(asm, 9, S_VCE)
    asm.mul(10, 23, 19)
    asm.add(10, 10, 23)
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.ldr_d_lit(1, "k_zero")
    asm.fmax_d(0, 0, 1)
    asm.fsqrt_d(0, 0)
    asm.bl("_print_f64")
    emit_print_newline(asm, "nl_fe9")
    asm.add_imm(23, 23, 1)
    asm.b("_fe_pse")

    asm.label("_fe_ret")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_kernel(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _emit_rodata_constants(asm)

    # Entry point (_start)
    _emit_stage0_open_and_alloc(asm)

    asm.isb()
    asm.mrs_cntvct(19)
    _st_s(asm, 19, S_TICKS_START)
    _ld_s(asm, 9, S_MODE)
    asm.cmp_imm(9, 1)
    asm.b_cond("eq", "_main_fe")
    asm.bl("_run_re")
    asm.b("_main_timed")
    asm.label("_main_fe")
    asm.bl("_run_fe")

    asm.label("_main_timed")
    asm.isb()
    asm.mrs_cntvct(20)
    _ld_s(asm, 19, S_TICKS_START)
    asm.sub(20, 20, 19)
    _st_s(asm, 20, S_TICKS_TOTAL)
    asm.mrs_cntfrq(21)
    _st_s(asm, 21, S_CNTFRQ)

    emit_write_literal(asm, "lbl_ticks", b"TICKS_TOTAL=")
    _ld_s(asm, 0, S_TICKS_TOTAL)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_t0")

    emit_write_literal(asm, "lbl_frq", b"CNTFRQ=")
    _ld_s(asm, 0, S_CNTFRQ)
    asm.bl("_print_u64")
    emit_print_newline(asm, "nl_t1")

    _ld_s(asm, 0, S_WS_PTR)
    _ld_s(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    emit_exit(asm, 0)

    # Subroutines
    _emit_exp_2d_subroutine(asm)
    _emit_log_2d_subroutine(asm)
    _emit_scalar_math_helpers(asm)
    _emit_linear_algebra(asm)
    _emit_gauss_hermite_subroutine(asm)
    _emit_eval_re_all_subroutine(asm)
    _emit_compute_fd_neg_hess(asm)
    _emit_run_re_subroutine(asm)
    _emit_clogit_subroutines(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_xtlogit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit raw Apple Silicon ARM64+NEON xtlogit binary")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "build" / "silicon_xtlogit",
        help="Output Mach-O binary path",
    )
    args = parser.parse_args()
    meta = build_kernel(args.out)
    print(
        f"Emitted {meta['binary']}: {meta['total_bytes']} bytes "
        f"({meta['instruction_count']} insns, rodata={meta['rodata_bytes']} B, "
        f"sha256={meta['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
