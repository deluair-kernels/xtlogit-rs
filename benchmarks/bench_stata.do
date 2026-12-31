version 19
set more off
args input
import delimited using "`input'", clear varnames(1) asdouble
timer clear 1
timer on 1
quietly logit y age tenure south
matrix init = e(b)
quietly clogit y age tenure south, group(panel_id) tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-14) from(init, skip) iterate(40)
timer off 1
quietly timer list 1
display "ELAPSED_MS=" %23.17g (1000*r(t1))
display "LL=" %23.17g e(ll)
display "N_USED=" e(N)
display "CONVERGED=" e(converged)
local i = 0
foreach v in age tenure south {
    display "BETA_`i'=" %23.17g _b[`v']
    display "SE_`i'=" %23.17g _se[`v']
    local ++i
}
display "STATA_VERSION=" c(stata_version)
