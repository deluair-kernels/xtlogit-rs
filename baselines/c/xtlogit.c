#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef M_SQRT2
#define M_SQRT2 1.41421356237309504880
#endif

typedef struct {
    uint64_t n_obs;
    uint64_t k_covs;
    uint64_t n_panels;
    uint64_t n_quad;
    uint64_t model_mode;
    uint64_t max_iter;
    double tol;
    double *x;
    double *y;
    uint64_t *panel_offsets;
    uint32_t *time_ids;
} XtlogtData;

static double dot_vec(const double *a, const double *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static double max_abs_vec(const double *v, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double a = fabs(v[i]);
        if (a > m) m = a;
    }
    return m;
}

static double sigmoid_d(double eta) {
    if (eta >= 0.0) {
        double e = exp(-eta);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(eta);
        return e / (1.0 + e);
    }
}

static double log1p_exp_d(double eta) {
    if (eta > 0.0) return eta + log1p(exp(-eta));
    return log1p(exp(eta));
}

static double log_add_exp_d(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    if (a >= b) return a + log1p(exp(b - a));
    return b + log1p(exp(a - b));
}

static double norm_pdf_d(double z) {
    return 0.39894228040143267794 * exp(-0.5 * z * z);
}

static double norm_cdf_d(double z) {
    if (z >= 0.0) return 1.0 - 0.5 * erfc(z / M_SQRT2);
    return 0.5 * erfc(-z / M_SQRT2);
}

static double log_norm_cdf_d(double z) {
    if (z > -5.0) {
        double p = norm_cdf_d(z);
        return log(p > 1e-300 ? p : 1e-300);
    }
    double inv_z2 = 1.0 / (z * z);
    double corr = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - 15.0 * inv_z2));
    double log_phi = -0.5 * z * z - 0.5 * log(2.0 * M_PI);
    return log_phi - log(-z) + log(corr > 1e-12 ? corr : 1e-12);
}

static void link_eval_d(double y, double eta, uint64_t mode, double *ll, double *g, double *h) {
    if (mode == 2) {
        double ec = eta < -35.0 ? -35.0 : (eta > 35.0 ? 35.0 : eta);
        double phi = norm_pdf_d(ec);
        double lp1 = log_norm_cdf_d(ec);
        double lp0 = log_norm_cdf_d(-ec);
        *ll = y * lp1 + (1.0 - y) * lp0;
        double r1;
        if (ec > -8.0) {
            double p = norm_cdf_d(ec);
            r1 = phi / (p > 1e-300 ? p : 1e-300);
        } else {
            double z = -ec;
            r1 = z + 1.0 / z - 2.0 / (z * z * z);
        }
        double r0;
        if (ec < 8.0) {
            double p0 = norm_cdf_d(-ec);
            r0 = phi / (p0 > 1e-300 ? p0 : 1e-300);
        } else {
            double z = ec;
            r0 = z + 1.0 / z - 2.0 / (z * z * z);
        }
        *g = y * r1 - (1.0 - y) * r0;
        double hv = y * r1 * (r1 + ec) + (1.0 - y) * r0 * (r0 - ec);
        *h = hv > 1e-15 ? hv : 1e-15;
    } else {
        double mu = sigmoid_d(eta);
        *ll = y * eta - log1p_exp_d(eta);
        *g = y - mu;
        *h = mu * (1.0 - mu);
    }
}

static int solve_linear(const double *a_in, const double *b_in, size_t n, double *x_out) {
    double *mat = (double *)malloc(n * n * sizeof(double));
    double *rhs = (double *)malloc(n * sizeof(double));
    if (!mat || !rhs) {
        free(mat);
        free(rhs);
        return -1;
    }
    memcpy(mat, a_in, n * n * sizeof(double));
    memcpy(rhs, b_in, n * sizeof(double));

    for (size_t col = 0; col < n; col++) {
        size_t piv_row = col;
        double piv_val = fabs(mat[col * n + col]);
        for (size_t row = col + 1; row < n; row++) {
            double v = fabs(mat[row * n + col]);
            if (v > piv_val) {
                piv_val = v;
                piv_row = row;
            }
        }
        if (!isfinite(piv_val) || piv_val <= 1e-14) {
            free(mat);
            free(rhs);
            return -1;
        }
        if (piv_row != col) {
            for (size_t k = col; k < n; k++) {
                double tmp = mat[col * n + k];
                mat[col * n + k] = mat[piv_row * n + k];
                mat[piv_row * n + k] = tmp;
            }
            double tr = rhs[col];
            rhs[col] = rhs[piv_row];
            rhs[piv_row] = tr;
        }
        double inv_diag = 1.0 / mat[col * n + col];
        for (size_t row = col + 1; row < n; row++) {
            double factor = mat[row * n + col] * inv_diag;
            if (factor == 0.0) continue;
            mat[row * n + col] = 0.0;
            for (size_t k = col + 1; k < n; k++) {
                mat[row * n + k] -= factor * mat[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for (size_t ii = n; ii > 0; ii--) {
        size_t i = ii - 1;
        double sum = rhs[i];
        for (size_t k = i + 1; k < n; k++) sum -= mat[i * n + k] * x_out[k];
        x_out[i] = sum / mat[i * n + i];
    }
    free(mat);
    free(rhs);
    return 0;
}

static int invert_mat(const double *a_in, size_t n, double *inv_out) {
    size_t stride = 2 * n;
    double *aug = (double *)calloc(n * stride, sizeof(double));
    if (!aug) return -1;
    for (size_t r = 0; r < n; r++) {
        memcpy(&aug[r * stride], &a_in[r * n], n * sizeof(double));
        aug[r * stride + n + r] = 1.0;
    }
    for (size_t col = 0; col < n; col++) {
        size_t piv_row = col;
        double piv_val = fabs(aug[col * stride + col]);
        for (size_t row = col + 1; row < n; row++) {
            double v = fabs(aug[row * stride + col]);
            if (v > piv_val) {
                piv_val = v;
                piv_row = row;
            }
        }
        if (!isfinite(piv_val) || piv_val <= 1e-14) {
            free(aug);
            return -1;
        }
        if (piv_row != col) {
            for (size_t k = 0; k < stride; k++) {
                double tmp = aug[col * stride + k];
                aug[col * stride + k] = aug[piv_row * stride + k];
                aug[piv_row * stride + k] = tmp;
            }
        }
        double inv_diag = 1.0 / aug[col * stride + col];
        for (size_t k = 0; k < stride; k++) aug[col * stride + k] *= inv_diag;
        for (size_t row = 0; row < n; row++) {
            if (row == col) continue;
            double factor = aug[row * stride + col];
            if (factor == 0.0) continue;
            for (size_t k = 0; k < stride; k++) aug[row * stride + k] -= factor * aug[col * stride + k];
        }
    }
    for (size_t r = 0; r < n; r++) {
        memcpy(&inv_out[r * n], &aug[r * stride + n], n * sizeof(double));
    }
    free(aug);
    return 0;
}

static void gauss_hermite_nodes(size_t n, double *nodes, double *log_prob_w) {
    if (n == 1) {
        nodes[0] = 0.0;
        log_prob_w[0] = 0.0;
        return;
    }
    size_t m = (n + 1) / 2;
    double pim4 = pow(M_PI, -0.25);
    double log_inv_sqrt_pi = -0.5 * log(M_PI);
    double x = 0.0;
    for (size_t i = 0; i < m; i++) {
        if (i == 0) {
            x = sqrt((double)(2 * n + 1)) - 1.85575 * pow((double)(2 * n + 1), -1.0 / 6.0);
        } else if (i == 1) {
            x -= 1.14 * pow((double)n, 0.426) / x;
        } else if (i == 2) {
            x = 1.86 * x - 0.86 * nodes[n - 1];
        } else if (i == 3) {
            x = 1.91 * x - 0.91 * nodes[n - 2];
        } else {
            x = 2.0 * x - nodes[n - i + 1];
        }
        for (int it = 0; it < 25; it++) {
            double p1 = pim4;
            double p2 = 0.0;
            for (size_t j = 1; j <= n; j++) {
                double p3 = p2;
                p2 = p1;
                double jf = (double)j;
                p1 = x * sqrt(2.0 / jf) * p2 - sqrt((jf - 1.0) / jf) * p3;
            }
            double pp = sqrt(2.0 * (double)n) * p2;
            double dx = p1 / pp;
            x -= dx;
            if (fabs(dx) <= 1e-15 * (1.0 + fabs(x))) break;
        }
        double q1 = pim4;
        double q2 = 0.0;
        for (size_t j = 1; j <= n; j++) {
            double q3 = q2;
            q2 = q1;
            double jf = (double)j;
            q1 = x * sqrt(2.0 / jf) * q2 - sqrt((jf - 1.0) / jf) * q3;
        }
        double pp = sqrt(2.0 * (double)n) * q2;
        double lpw = log(2.0 / (pp * pp)) + log_inv_sqrt_pi;
        size_t hi = n - 1 - i;
        size_t lo = i;
        if (hi == lo) {
            nodes[lo] = 0.0;
            log_prob_w[lo] = lpw;
        } else {
            nodes[hi] = x;
            nodes[lo] = -x;
            log_prob_w[hi] = lpw;
            log_prob_w[lo] = lpw;
        }
    }
}

static int read_xtlogt01(const char *path, XtlogtData *out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    long fsz = ftell(fp);
    if (fsz < 64) {
        fclose(fp);
        return -1;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) {
        fclose(fp);
        return -1;
    }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    if (memcmp(buf, "XTLOGT01", 8) != 0) {
        free(buf);
        return -1;
    }
    memcpy(&out->n_obs, buf + 8, 8);
    memcpy(&out->k_covs, buf + 16, 8);
    memcpy(&out->n_panels, buf + 24, 8);
    memcpy(&out->n_quad, buf + 32, 8);
    memcpy(&out->model_mode, buf + 40, 8);
    memcpy(&out->max_iter, buf + 48, 8);
    memcpy(&out->tol, buf + 56, 8);
    if (out->n_obs == 0 || out->k_covs == 0 || out->n_panels == 0 || out->n_quad == 0
        || out->max_iter == 0 || !isfinite(out->tol) || out->tol <= 0.0) {
        free(buf);
        return -1;
    }
    size_t need = 64 + (size_t)out->n_obs * (size_t)out->k_covs * 8 + (size_t)out->n_obs * 8
                  + (size_t)(out->n_panels + 1) * 8 + (size_t)out->n_obs * 4;
    if ((size_t)fsz < need) {
        free(buf);
        return -1;
    }
    size_t off = 64;
    out->x = (double *)malloc((size_t)out->n_obs * (size_t)out->k_covs * sizeof(double));
    out->y = (double *)malloc((size_t)out->n_obs * sizeof(double));
    out->panel_offsets = (uint64_t *)malloc((size_t)(out->n_panels + 1) * sizeof(uint64_t));
    out->time_ids = (uint32_t *)malloc((size_t)out->n_obs * sizeof(uint32_t));
    if (!out->x || !out->y || !out->panel_offsets || !out->time_ids) {
        free(buf);
        return -1;
    }
    memcpy(out->x, buf + off, (size_t)out->n_obs * (size_t)out->k_covs * 8);
    off += (size_t)out->n_obs * (size_t)out->k_covs * 8;
    memcpy(out->y, buf + off, (size_t)out->n_obs * 8);
    off += (size_t)out->n_obs * 8;
    memcpy(out->panel_offsets, buf + off, (size_t)(out->n_panels + 1) * 8);
    off += (size_t)(out->n_panels + 1) * 8;
    memcpy(out->time_ids, buf + off, (size_t)out->n_obs * 4);
    free(buf);

    for (size_t i = 0; i < (size_t)out->n_obs * (size_t)out->k_covs; i++) {
        if (!isfinite(out->x[i])) return -1;
    }
    for (size_t i = 0; i < (size_t)out->n_obs; i++) {
        if (!isfinite(out->y[i]) || (out->y[i] != 0.0 && out->y[i] != 1.0)) return -1;
    }
    if (out->panel_offsets[0] != 0 || out->panel_offsets[out->n_panels] != out->n_obs) return -1;
    for (size_t g = 0; g < (size_t)out->n_panels; g++) {
        if (out->panel_offsets[g + 1] <= out->panel_offsets[g]) return -1;
    }
    return 0;
}

static double eval_re_all(
    const XtlogtData *d,
    const double *theta,
    const double *nodes,
    const double *log_prob_w,
    double *u_modes,
    double *xb_all,
    double *grad_out,
    int need_grad,
    double *log_terms,
    double *grad_beta_q,
    double *grad_psi_q) {
    size_t k = (size_t)d->k_covs;
    size_t q_len = (size_t)d->n_quad;
    double psi = theta[k];
    if (psi < -14.0) psi = -14.0;
    if (psi > 6.0) psi = 6.0;
    double sigma_u = exp(psi);
    double s2 = sigma_u * sigma_u;

    for (size_t i = 0; i < (size_t)d->n_obs; i++) {
        xb_all[i] = dot_vec(&d->x[i * k], theta, k);
    }

    double total_ll = 0.0;
    if (need_grad) memset(grad_out, 0, (k + 1) * sizeof(double));

    for (size_t g = 0; g < (size_t)d->n_panels; g++) {
        size_t r0 = (size_t)d->panel_offsets[g];
        size_t r1 = (size_t)d->panel_offsets[g + 1];

        double u = u_modes[g];
        for (int it = 0; it < 12; it++) {
            double h1 = -u;
            double h2 = 1.0;
            for (size_t r = r0; r < r1; r++) {
                double lli, gi, hi;
                link_eval_d(d->y[r], xb_all[r] + sigma_u * u, d->model_mode, &lli, &gi, &hi);
                h1 += sigma_u * gi;
                h2 += s2 * hi;
            }
            double step = h1 / (h2 > 1.0 ? h2 : 1.0);
            u += step;
            if (fabs(step) <= 1e-12 * (1.0 + fabs(u))) break;
        }
        double h2_final = 1.0;
        for (size_t r = r0; r < r1; r++) {
            double lli, gi, hi;
            link_eval_d(d->y[r], xb_all[r] + sigma_u * u, d->model_mode, &lli, &gi, &hi);
            h2_final += s2 * hi;
        }
        u_modes[g] = u;
        double tau_hat = 1.0 / sqrt(h2_final > 1.0 ? h2_final : 1.0);

        if (need_grad) {
            memset(grad_beta_q, 0, q_len * k * sizeof(double));
            memset(grad_psi_q, 0, q_len * sizeof(double));
        }

        double max_lt = -INFINITY;
        for (size_t q = 0; q < q_len; q++) {
            double z = nodes[q];
            double u_iq = u + M_SQRT2 * tau_hat * z;
            double shift = sigma_u * u_iq;
            double g_i = 0.0;
            if (d->model_mode == 0) {
                if (need_grad) {
                    double sum_gi = 0.0;
                    for (size_t r = r0; r < r1; r++) {
                        double eta = xb_all[r] + shift;
                        double mu = sigmoid_d(eta);
                        g_i += d->y[r] * eta - log1p_exp_d(eta);
                        double gi = d->y[r] - mu;
                        sum_gi += gi;
                        const double *row = &d->x[r * k];
                        for (size_t j = 0; j < k; j++) grad_beta_q[q * k + j] += gi * row[j];
                    }
                    grad_psi_q[q] = sum_gi * shift;
                } else {
                    for (size_t r = r0; r < r1; r++) {
                        double eta = xb_all[r] + shift;
                        g_i += d->y[r] * eta - log1p_exp_d(eta);
                    }
                }
            } else {
                for (size_t r = r0; r < r1; r++) {
                    double lli, gi, hi;
                    link_eval_d(d->y[r], xb_all[r] + shift, d->model_mode, &lli, &gi, &hi);
                    g_i += lli;
                    if (need_grad) {
                        const double *row = &d->x[r * k];
                        for (size_t j = 0; j < k; j++) grad_beta_q[q * k + j] += gi * row[j];
                        grad_psi_q[q] += gi * shift;
                    }
                }
            }
            double lt = log_prob_w[q] + g_i - 0.5 * u_iq * u_iq + z * z;
            log_terms[q] = lt;
            if (lt > max_lt) max_lt = lt;
        }

        double sum_exp = 0.0;
        for (size_t q = 0; q < q_len; q++) sum_exp += exp(log_terms[q] - max_lt);
        total_ll += log(tau_hat) + max_lt + log(sum_exp);

        if (need_grad) {
            double inv_sum = 1.0 / sum_exp;
            for (size_t q = 0; q < q_len; q++) {
                double omega = exp(log_terms[q] - max_lt) * inv_sum;
                for (size_t j = 0; j < k; j++) grad_out[j] += omega * grad_beta_q[q * k + j];
                grad_out[k] += omega * grad_psi_q[q];
            }
        }
    }
    return total_ll;
}

static int run_re(const XtlogtData *d) {
    size_t k = (size_t)d->k_covs;
    size_t dim = k + 1;
    size_t q_len = (size_t)d->n_quad;

    double *nodes = (double *)malloc(q_len * sizeof(double));
    double *log_prob_w = (double *)malloc(q_len * sizeof(double));
    gauss_hermite_nodes(q_len, nodes, log_prob_w);

    /* Pooled GLM warm start */
    double *b_pool = (double *)calloc(k, sizeof(double));
    double *g_pool = (double *)malloc(k * sizeof(double));
    double *h_pool = (double *)malloc(k * k * sizeof(double));
    double *step_p = (double *)malloc(k * sizeof(double));
    double *cand_p = (double *)malloc(k * sizeof(double));
    double ll_pooled = 0.0;

    for (int it = 0; it < 60; it++) {
        ll_pooled = 0.0;
        memset(g_pool, 0, k * sizeof(double));
        memset(h_pool, 0, k * k * sizeof(double));
        for (size_t i = 0; i < (size_t)d->n_obs; i++) {
            double lli, gi, hi;
            link_eval_d(d->y[i], dot_vec(&d->x[i * k], b_pool, k), d->model_mode, &lli, &gi, &hi);
            ll_pooled += lli;
            const double *row = &d->x[i * k];
            for (size_t r = 0; r < k; r++) {
                g_pool[r] += gi * row[r];
                double hr = hi * row[r];
                for (size_t c = 0; c < k; c++) h_pool[r * k + c] += hr * row[c];
            }
        }
        if (max_abs_vec(g_pool, k) <= 1e-10) break;
        if (solve_linear(h_pool, g_pool, k, step_p) != 0) break;
        double slope = dot_vec(g_pool, step_p, k);
        if (slope < 0.0) slope = 0.0;
        double alpha = 1.0;
        int acc = 0;
        while (alpha >= 1e-12) {
            for (size_t j = 0; j < k; j++) cand_p[j] = b_pool[j] + alpha * step_p[j];
            double cll = 0.0;
            for (size_t i = 0; i < (size_t)d->n_obs; i++) {
                double lli, gi, hi;
                link_eval_d(d->y[i], dot_vec(&d->x[i * k], cand_p, k), d->model_mode, &lli, &gi, &hi);
                cll += lli;
            }
            if (isfinite(cll) && cll >= ll_pooled + 1e-4 * alpha * slope - 1e-12) {
                memcpy(b_pool, cand_p, k * sizeof(double));
                acc = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!acc || alpha * max_abs_vec(step_p, k) <= 1e-12) break;
    }
    double *vce_pool = (double *)malloc(k * k * sizeof(double));
    invert_mat(h_pool, k, vce_pool);

    double *u_modes = (double *)calloc((size_t)d->n_panels, sizeof(double));
    double *tmp_modes = (double *)calloc((size_t)d->n_panels, sizeof(double));
    double *xb_all = (double *)malloc((size_t)d->n_obs * sizeof(double));
    double *log_terms = (double *)malloc(q_len * sizeof(double));
    double *grad_beta_q = (double *)malloc(q_len * k * sizeof(double));
    double *grad_psi_q = (double *)malloc(q_len * sizeof(double));

    double *theta = (double *)calloc(dim, sizeof(double));
    double *cand = (double *)calloc(dim, sizeof(double));
    double *grad = (double *)calloc(dim, sizeof(double));
    double *next_grad = (double *)calloc(dim, sizeof(double));

    double sig_e2 = (d->model_mode == 2) ? 1.0 : (M_PI * M_PI / 3.0);
    const double grid[4] = {0.25, 0.6, 1.1, 1.7};
    double best_ll = -INFINITY;
    for (int gi = 0; gi < 4; gi++) {
        double sig0 = grid[gi];
        double scale = sqrt(1.0 + sig0 * sig0 / sig_e2);
        for (size_t j = 0; j < k; j++) cand[j] = b_pool[j] * scale;
        cand[k] = log(sig0);
        memset(tmp_modes, 0, (size_t)d->n_panels * sizeof(double));
        double ll_c = eval_re_all(d, cand, nodes, log_prob_w, tmp_modes, xb_all, grad, 0, log_terms, grad_beta_q, grad_psi_q);
        if (isfinite(ll_c) && ll_c > best_ll) {
            best_ll = ll_c;
            memcpy(theta, cand, dim * sizeof(double));
            memcpy(u_modes, tmp_modes, (size_t)d->n_panels * sizeof(double));
        }
    }

    double ll = eval_re_all(d, theta, nodes, log_prob_w, u_modes, xb_all, grad, 1, log_terms, grad_beta_q, grad_psi_q);

    double *inv_h = (double *)calloc(dim * dim, sizeof(double));
    for (size_t r = 0; r < k; r++) {
        for (size_t c = 0; c < k; c++) inv_h[r * dim + c] = vce_pool[r * k + c];
    }
    inv_h[k * dim + k] = 0.05;

    double *dir = (double *)malloc(dim * sizeof(double));
    double *s_vec = (double *)malloc(dim * sizeof(double));
    double *y_vec = (double *)malloc(dim * sizeof(double));
    double *hy = (double *)malloc(dim * sizeof(double));

    int converged = max_abs_vec(grad, dim) <= d->tol;
    size_t iters = 0;
    while (!converged && iters < (size_t)d->max_iter) {
        iters++;
        for (size_t r = 0; r < dim; r++) dir[r] = dot_vec(&inv_h[r * dim], grad, dim);
        double slope = dot_vec(grad, dir, dim);
        if (!isfinite(slope) || slope <= 0.0) {
            memset(inv_h, 0, dim * dim * sizeof(double));
            for (size_t j = 0; j < dim; j++) {
                inv_h[j * dim + j] = 0.1;
                dir[j] = 0.1 * grad[j];
            }
            slope = dot_vec(grad, dir, dim);
        }
        double alpha = 1.0;
        int accepted = 0;
        double next_ll = ll;
        while (alpha >= 1e-12) {
            for (size_t j = 0; j < dim; j++) cand[j] = theta[j] + alpha * dir[j];
            if (cand[k] < -12.0) cand[k] = -12.0;
            if (cand[k] > 5.0) cand[k] = 5.0;
            double cll = eval_re_all(d, cand, nodes, log_prob_w, u_modes, xb_all, next_grad, 0, log_terms, grad_beta_q, grad_psi_q);
            if (isfinite(cll) && cll >= ll + 1e-4 * alpha * slope - 1e-12) {
                next_ll = cll;
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;

        eval_re_all(d, cand, nodes, log_prob_w, u_modes, xb_all, next_grad, 1, log_terms, grad_beta_q, grad_psi_q);
        double s_norm2 = 0.0, y_norm2 = 0.0;
        for (size_t j = 0; j < dim; j++) {
            s_vec[j] = cand[j] - theta[j];
            y_vec[j] = grad[j] - next_grad[j];
            s_norm2 += s_vec[j] * s_vec[j];
            y_norm2 += y_vec[j] * y_vec[j];
        }
        double ys = dot_vec(y_vec, s_vec, dim);
        memcpy(theta, cand, dim * sizeof(double));
        ll = next_ll;
        memcpy(grad, next_grad, dim * sizeof(double));

        if (ys > 1e-14 * sqrt(s_norm2) * sqrt(y_norm2)) {
            double rho_b = 1.0 / ys;
            for (size_t r = 0; r < dim; r++) hy[r] = dot_vec(&inv_h[r * dim], y_vec, dim);
            double yhy = dot_vec(y_vec, hy, dim);
            double coef = rho_b + rho_b * rho_b * yhy;
            for (size_t r = 0; r < dim; r++) {
                for (size_t c = 0; c < dim; c++) {
                    inv_h[r * dim + c] += coef * s_vec[r] * s_vec[c] - rho_b * (s_vec[r] * hy[c] + hy[r] * s_vec[c]);
                }
            }
        }
        if (max_abs_vec(grad, dim) <= d->tol || max_abs_vec(s_vec, dim) <= d->tol * 1e-2) {
            converged = 1;
        }
    }

    double *neg_hess = (double *)calloc(dim * dim, sizeof(double));
    double *tp = (double *)malloc(dim * sizeof(double));
    double *tm = (double *)malloc(dim * sizeof(double));
    double *gp = (double *)malloc(dim * sizeof(double));
    double *gm = (double *)malloc(dim * sizeof(double));

    for (int pol = 0; pol < 2; pol++) {
        if (max_abs_vec(grad, dim) <= d->tol) {
            converged = 1;
            break;
        }
        for (size_t col = 0; col < dim; col++) {
            double hc = 1e-6 * (1.0 + fabs(theta[col]));
            memcpy(tp, theta, dim * sizeof(double));
            memcpy(tm, theta, dim * sizeof(double));
            tp[col] += hc;
            tm[col] -= hc;
            eval_re_all(d, tp, nodes, log_prob_w, u_modes, xb_all, gp, 1, log_terms, grad_beta_q, grad_psi_q);
            eval_re_all(d, tm, nodes, log_prob_w, u_modes, xb_all, gm, 1, log_terms, grad_beta_q, grad_psi_q);
            for (size_t row = 0; row < dim; row++) {
                neg_hess[row * dim + col] = -(gp[row] - gm[row]) / (2.0 * hc);
            }
        }
        for (size_t r = 0; r < dim; r++) {
            for (size_t c = r + 1; c < dim; c++) {
                double avg = 0.5 * (neg_hess[r * dim + c] + neg_hess[c * dim + r]);
                neg_hess[r * dim + c] = avg;
                neg_hess[c * dim + r] = avg;
            }
        }
        if (solve_linear(neg_hess, grad, dim, dir) != 0) break;
        double slope = dot_vec(grad, dir, dim);
        if (!(slope > 0.0 && isfinite(slope))) break;
        double alpha = 1.0;
        int moved = 0;
        while (alpha >= 1e-8) {
            for (size_t j = 0; j < dim; j++) cand[j] = theta[j] + alpha * dir[j];
            if (cand[k] < -12.0) cand[k] = -12.0;
            if (cand[k] > 5.0) cand[k] = 5.0;
            double cll = eval_re_all(d, cand, nodes, log_prob_w, u_modes, xb_all, next_grad, 1, log_terms, grad_beta_q, grad_psi_q);
            if (isfinite(cll) && cll >= ll - 1e-12) {
                memcpy(theta, cand, dim * sizeof(double));
                ll = cll;
                memcpy(grad, next_grad, dim * sizeof(double));
                moved = 1;
                iters++;
                break;
            }
            alpha *= 0.5;
        }
        if (!moved || max_abs_vec(grad, dim) <= d->tol) {
            converged = max_abs_vec(grad, dim) <= d->tol;
            break;
        }
    }

    for (size_t col = 0; col < dim; col++) {
        double hc = 1e-6 * (1.0 + fabs(theta[col]));
        memcpy(tp, theta, dim * sizeof(double));
        memcpy(tm, theta, dim * sizeof(double));
        tp[col] += hc;
        tm[col] -= hc;
        eval_re_all(d, tp, nodes, log_prob_w, u_modes, xb_all, gp, 1, log_terms, grad_beta_q, grad_psi_q);
        eval_re_all(d, tm, nodes, log_prob_w, u_modes, xb_all, gm, 1, log_terms, grad_beta_q, grad_psi_q);
        for (size_t row = 0; row < dim; row++) {
            neg_hess[row * dim + col] = -(gp[row] - gm[row]) / (2.0 * hc);
        }
    }
    for (size_t r = 0; r < dim; r++) {
        for (size_t c = r + 1; c < dim; c++) {
            double avg = 0.5 * (neg_hess[r * dim + c] + neg_hess[c * dim + r]);
            neg_hess[r * dim + c] = avg;
            neg_hess[c * dim + r] = avg;
        }
    }

    double *vce = (double *)malloc(dim * dim * sizeof(double));
    if (invert_mat(neg_hess, dim, vce) != 0) {
        for (size_t j = 0; j < dim; j++) neg_hess[j * dim + j] += 1e-8;
        invert_mat(neg_hess, dim, vce);
    }

    double sigma_u = exp(theta[k]);
    double lnsig2u = 2.0 * theta[k];
    double su2 = sigma_u * sigma_u;
    double rho = su2 / (su2 + sig_e2);
    double lr_rho = 2.0 * (ll - ll_pooled);
    if (lr_rho < 0.0) lr_rho = 0.0;

    printf("MODE=%llu\n", (unsigned long long)d->model_mode);
    printf("LL=%.12f\n", ll);
    printf("LL_POOLED=%.12f\n", ll_pooled);
    printf("LR_RHO=%.12f\n", lr_rho);
    printf("SIGMA_U=%.12f\n", sigma_u);
    printf("LNSIG2U=%.12f\n", lnsig2u);
    printf("RHO=%.12f\n", rho);
    printf("ITERS=%zu\n", iters);
    printf("CONVERGED=%d\n", converged ? 1 : 0);
    for (size_t j = 0; j < k; j++) printf("BETA_%zu=%.12f\n", j, theta[j]);
    for (size_t j = 0; j < k; j++) printf("SE_%zu=%.12f\n", j, sqrt(fmax(0.0, vce[j * dim + j])));
    printf("SE_%zu=%.12f\n", k, 2.0 * sqrt(fmax(0.0, vce[k * dim + k])));

    free(nodes);
    free(log_prob_w);
    free(b_pool);
    free(g_pool);
    free(h_pool);
    free(step_p);
    free(cand_p);
    free(vce_pool);
    free(u_modes);
    free(tmp_modes);
    free(xb_all);
    free(log_terms);
    free(grad_beta_q);
    free(grad_psi_q);
    free(theta);
    free(cand);
    free(grad);
    free(next_grad);
    free(inv_h);
    free(dir);
    free(s_vec);
    free(y_vec);
    free(hy);
    free(neg_hess);
    free(tp);
    free(tm);
    free(gp);
    free(gm);
    free(vce);
    return 0;
}

static double clogit_panel_c(
    const double *xp,
    const double *yp,
    size_t t_len,
    size_t k,
    size_t k_sum,
    const double *beta,
    double *score_out,
    double *hess_out,
    int need_hess) {
    size_t stride = k_sum + 1;
    double *eta_s = (double *)malloc(t_len * sizeof(double));
    double *f_dp = (double *)malloc((t_len + 1) * stride * sizeof(double));
    double *b_dp = (double *)malloc((t_len + 1) * stride * sizeof(double));
    double *l_t = (double *)malloc(t_len * sizeof(double));
    double *p_t = (double *)malloc(t_len * sizeof(double));

    double eta_max = -INFINITY;
    for (size_t t = 0; t < t_len; t++) {
        double e = dot_vec(&xp[t * k], beta, k);
        eta_s[t] = e;
        if (e > eta_max) eta_max = e;
    }
    for (size_t t = 0; t < t_len; t++) eta_s[t] -= eta_max;

    for (size_t i = 0; i < (t_len + 1) * stride; i++) {
        f_dp[i] = -INFINITY;
        b_dp[i] = -INFINITY;
    }
    f_dp[0] = 0.0;
    for (size_t t = 0; t < t_len; t++) {
        f_dp[(t + 1) * stride] = 0.0;
        size_t max_s = (t + 1) < k_sum ? (t + 1) : k_sum;
        double et = eta_s[t];
        for (size_t s = 1; s <= max_s; s++) {
            f_dp[(t + 1) * stride + s] = log_add_exp_d(f_dp[t * stride + s], f_dp[t * stride + s - 1] + et);
        }
    }
    double log_r = f_dp[t_len * stride + k_sum];
    double sum_ye = 0.0;
    for (size_t t = 0; t < t_len; t++) sum_ye += yp[t] * eta_s[t];
    double ll = sum_ye - log_r;

    b_dp[t_len * stride] = 0.0;
    for (size_t tt = t_len; tt > 0; tt--) {
        size_t t = tt - 1;
        b_dp[t * stride] = 0.0;
        size_t max_s = (t_len - t) < k_sum ? (t_len - t) : k_sum;
        double et = eta_s[t];
        for (size_t s = 1; s <= max_s; s++) {
            b_dp[t * stride + s] = log_add_exp_d(b_dp[(t + 1) * stride + s], b_dp[(t + 1) * stride + s - 1] + et);
        }
    }

    for (size_t t = 0; t < t_len; t++) {
        double lt = -INFINITY;
        for (size_t s = 0; s < k_sum; s++) {
            double ft = f_dp[t * stride + s];
            double bt = b_dp[(t + 1) * stride + (k_sum - 1 - s)];
            if (isfinite(ft) && isfinite(bt)) lt = log_add_exp_d(lt, ft + bt);
        }
        l_t[t] = lt;
        p_t[t] = isfinite(lt) ? exp(eta_s[t] + lt - log_r) : 0.0;
    }

    memset(score_out, 0, k * sizeof(double));
    for (size_t t = 0; t < t_len; t++) {
        double diff = yp[t] - p_t[t];
        for (size_t j = 0; j < k; j++) score_out[j] += diff * xp[t * k + j];
    }

    if (need_hess) {
        memset(hess_out, 0, k * k * sizeof(double));
        double *df = (double *)calloc((t_len + 1) * stride, sizeof(double));
        double *db = (double *)calloc((t_len + 1) * stride, sizeof(double));
        for (size_t col = 0; col < k; col++) {
            memset(df, 0, (t_len + 1) * stride * sizeof(double));
            for (size_t t = 0; t < t_len; t++) {
                size_t max_s = (t + 1) < k_sum ? (t + 1) : k_sum;
                double et = eta_s[t];
                double vt = xp[t * k + col];
                for (size_t s = 1; s <= max_s; s++) {
                    double m = f_dp[(t + 1) * stride + s];
                    if (!isfinite(m)) continue;
                    double a = f_dp[t * stride + s];
                    double b = f_dp[t * stride + s - 1] + et;
                    double wa = isfinite(a) ? exp(a - m) : 0.0;
                    double wb = isfinite(b) ? exp(b - m) : 0.0;
                    df[(t + 1) * stride + s] = wa * df[t * stride + s] + wb * (df[t * stride + s - 1] + vt);
                }
            }
            memset(db, 0, (t_len + 1) * stride * sizeof(double));
            for (size_t tt = t_len; tt > 0; tt--) {
                size_t t = tt - 1;
                size_t max_s = (t_len - t) < k_sum ? (t_len - t) : k_sum;
                double et = eta_s[t];
                double vt = xp[t * k + col];
                for (size_t s = 1; s <= max_s; s++) {
                    double m = b_dp[t * stride + s];
                    if (!isfinite(m)) continue;
                    double a = b_dp[(t + 1) * stride + s];
                    double b = b_dp[(t + 1) * stride + s - 1] + et;
                    double wa = isfinite(a) ? exp(a - m) : 0.0;
                    double wb = isfinite(b) ? exp(b - m) : 0.0;
                    db[t * stride + s] = wa * db[(t + 1) * stride + s] + wb * (db[(t + 1) * stride + s - 1] + vt);
                }
            }
            double d_log_r = df[t_len * stride + k_sum];
            for (size_t t = 0; t < t_len; t++) {
                double lt = l_t[t];
                if (!isfinite(lt)) continue;
                double dlt = 0.0;
                for (size_t s = 0; s < k_sum; s++) {
                    double ft = f_dp[t * stride + s];
                    double bt = b_dp[(t + 1) * stride + (k_sum - 1 - s)];
                    if (isfinite(ft) && isfinite(bt)) {
                        double w = exp((ft + bt) - lt);
                        dlt += w * (df[t * stride + s] + db[(t + 1) * stride + (k_sum - 1 - s)]);
                    }
                }
                double vt = xp[t * k + col];
                double dp_t = p_t[t] * (vt + dlt - d_log_r);
                for (size_t r = 0; r < k; r++) hess_out[r * k + col] += xp[t * k + r] * dp_t;
            }
        }
        for (size_t r = 0; r < k; r++) {
            for (size_t c = r + 1; c < k; c++) {
                double avg = 0.5 * (hess_out[r * k + c] + hess_out[c * k + r]);
                hess_out[r * k + c] = avg;
                hess_out[c * k + r] = avg;
            }
        }
        free(df);
        free(db);
    }

    free(eta_s);
    free(f_dp);
    free(b_dp);
    free(l_t);
    free(p_t);
    return ll;
}

// Bounded short-panel version of the Rust moment recursion. Larger designs
// and extreme linear predictors fall back to the log-space reference.
static inline double short_panel(const double *x, const double *y, size_t t, size_t k,
                                 size_t count, const double *b, double *score,
                                 double *info, int need_hess) {
    size_t m = count < t-count ? count : t-count;
    double sign = m == count ? 1.0 : -1.0;
    double mass[9] = {1.0}, mean[9][4] = {{0}}, cov[9][4][4] = {{{0}}};
    double observed = 0;
    memset(score, 0, k*sizeof(double));
    for (size_t i = 0; i < t; ++i) {
        const double *row = x + i*k;
        double eta = sign * dot_vec(row, b, k);
        if (fabs(eta) > 20) return clogit_panel_c(x,y,t,k,count,b,score,info,need_hess);
        if ((y[i] > 0.5) == (sign > 0)) {
            observed += eta;
            for (size_t j=0; j<k; ++j) score[j] += sign*row[j];
        }
        double weight = exp(eta);
        for (size_t s = m < i+1 ? m : i+1; s; --s) {
            double inc = mass[s-1]*weight;
            double total = inc + mass[s];
            double inv = 1/total, p = inc*inv, q = mass[s]*inv;
            mass[s] = total;
            if (!need_hess) continue;
            double delta[4];
            for (size_t r=0; r<k; ++r) {
                double u = mean[s-1][r] + sign*row[r];
                delta[r] = u - mean[s][r];
                mean[s][r] = p*u + q*mean[s][r];
                for (size_t c=0; c<=r; ++c)
                    cov[s][r][c] = q*cov[s][r][c] + p*cov[s-1][r][c] + p*q*delta[r]*delta[c];
            }
        }
    }
    if (need_hess) {
        for (size_t r=0; r<k; ++r) {
            score[r] -= mean[m][r];
            for (size_t c=0; c<=r; ++c) info[r*k+c] = info[c*k+r] = cov[m][r][c];
        }
    }
    return observed-log(mass[m]);
}

static double panel_eval(const double *x, const double *y, size_t t, size_t k,
                         size_t count, const double *b, double *score,
                         double *info, int need_hess, int fast) {
    if (fast && t <= 16) {
        switch (k) {
            case 1: return short_panel(x,y,t,1,count,b,score,info,need_hess);
            case 2: return short_panel(x,y,t,2,count,b,score,info,need_hess);
            case 3: return short_panel(x,y,t,3,count,b,score,info,need_hess);
            case 4: return short_panel(x,y,t,4,count,b,score,info,need_hess);
        }
    }
    return clogit_panel_c(x,y,t,k,count,b,score,info,need_hess);
}

static int run_fe(const XtlogtData *d, int fast) {
    size_t k = (size_t)d->k_covs;
    double *beta = (double *)calloc(k, sizeof(double));
    double *cand = (double *)calloc(k, sizeof(double));
    double *grad = (double *)calloc(k, sizeof(double));
    double *hess = (double *)calloc(k * k, sizeof(double));
    double *step = (double *)calloc(k, sizeof(double));
    double *sc_i = (double *)malloc(k * sizeof(double));
    double *hs_i = (double *)malloc(k * k * sizeof(double));

    size_t n_used = 0, g_used = 0;
    double ll = 0.0;
    for (size_t g = 0; g < (size_t)d->n_panels; g++) {
        size_t r0 = (size_t)d->panel_offsets[g];
        size_t r1 = (size_t)d->panel_offsets[g + 1];
        size_t t_len = r1 - r0;
        size_t k_sum = 0;
        for (size_t r = r0; r < r1; r++) {
            if (d->y[r] > 0.5) k_sum++;
        }
        if (k_sum == 0 || k_sum == t_len) continue;
        n_used += t_len;
        g_used++;
        ll += panel_eval(&d->x[r0 * k], &d->y[r0], t_len, k, k_sum, beta, sc_i, hs_i, 1, fast);
        for (size_t j = 0; j < k; j++) grad[j] += sc_i[j];
        for (size_t idx = 0; idx < k * k; idx++) hess[idx] += hs_i[idx];
    }
    double ll_null = ll;
    int converged = max_abs_vec(grad, k) <= d->tol;
    size_t iters = 0;
    while (!converged && iters < (size_t)d->max_iter) {
        iters++;
        if (solve_linear(hess, grad, k, step) != 0) break;
        double slope = dot_vec(grad, step, k);
        double alpha = 1.0;
        int accepted = 0;
        while (alpha >= 1e-12) {
            for (size_t j = 0; j < k; j++) cand[j] = beta[j] + alpha * step[j];
            double cll = 0.0, comp = 0.0;
            for (size_t g = 0; g < (size_t)d->n_panels; g++) {
                size_t r0 = (size_t)d->panel_offsets[g];
                size_t r1 = (size_t)d->panel_offsets[g + 1];
                size_t t_len = r1 - r0;
                size_t k_sum = 0;
                for (size_t r = r0; r < r1; r++) {
                    if (d->y[r] > 0.5) k_sum++;
                }
                if (k_sum == 0 || k_sum == t_len) continue;
                double delta = panel_eval(&d->x[r0 * k], &d->y[r0], t_len, k, k_sum, cand, sc_i, hs_i, 0, fast) - comp;
                double next = cll + delta;
                comp = (next - cll) - delta;
                cll = next;
            }
            if (isfinite(cll) && cll >= ll + 1e-4 * alpha * slope - 8.0 * DBL_EPSILON * fabs(ll)) {
                ll = cll;
                memcpy(beta, cand, k * sizeof(double));
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
        memset(grad, 0, k * sizeof(double));
        memset(hess, 0, k * k * sizeof(double));
        for (size_t g = 0; g < (size_t)d->n_panels; g++) {
            size_t r0 = (size_t)d->panel_offsets[g];
            size_t r1 = (size_t)d->panel_offsets[g + 1];
            size_t t_len = r1 - r0;
            size_t k_sum = 0;
            for (size_t r = r0; r < r1; r++) {
                if (d->y[r] > 0.5) k_sum++;
            }
            if (k_sum == 0 || k_sum == t_len) continue;
            panel_eval(&d->x[r0 * k], &d->y[r0], t_len, k, k_sum, beta, sc_i, hs_i, 1, fast);
            for (size_t j = 0; j < k; j++) grad[j] += sc_i[j];
            for (size_t idx = 0; idx < k * k; idx++) hess[idx] += hs_i[idx];
        }
        if (max_abs_vec(grad, k) <= d->tol || alpha * max_abs_vec(step, k) <= d->tol * 1e-2) {
            converged = 1;
        }
    }

    double *vce = (double *)malloc(k * k * sizeof(double));
    invert_mat(hess, k, vce);
    printf("MODE=1\n");
    printf("LL=%.17g\n", ll);
    printf("LL_NULL=%.17g\n", ll_null);
    printf("PSEUDO_R2=%.17g\n", 1.0 - ll / ll_null);
    printf("LR_CHI2=%.17g\n", 2.0 * (ll - ll_null));
    printf("N_USED=%zu\n", n_used);
    printf("G_USED=%zu\n", g_used);
    printf("ITERS=%zu\n", iters);
    printf("CONVERGED=%d\n", converged ? 1 : 0);
    for (size_t j = 0; j < k; j++) printf("BETA_%zu=%.17g\n", j, beta[j]);
    for (size_t j = 0; j < k; j++) printf("SE_%zu=%.17g\n", j, sqrt(fmax(0.0, vce[j * k + j])));

    free(beta);
    free(cand);
    free(grad);
    free(hess);
    free(step);
    free(sc_i);
    free(hs_i);
    free(vce);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <fixture.bin>\n", argv[0]);
        return 1;
    }
    XtlogtData d;
    memset(&d, 0, sizeof(d));
    if (read_xtlogt01(argv[1], &d) != 0) {
        fprintf(stderr, "Error: invalid or unreadable XTLOGT01 file: %s\n", argv[1]);
        return 2;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc;
    if (d.model_mode == 1) {
        rc = run_fe(&d, argc == 3 && strcmp(argv[2], "--moments") == 0);
    } else if (d.model_mode == 0 || d.model_mode == 2) {
        rc = run_re(&d);
    } else {
        fprintf(stderr, "Error: unsupported model_mode=%llu\n", (unsigned long long)d.model_mode);
        rc = 2;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1e3) + ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);
    printf("ELAPSED_MS=%.6f\n", elapsed_ms);
    free(d.x);
    free(d.y);
    free(d.panel_offsets);
    free(d.time_ids);
    return rc;
}
