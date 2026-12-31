version 19
set more off
args model link
import delimited using "panel.csv", clear varnames(1) asdouble
xtset panel_id time_id
local cmd xt`link'
local vars age tenure south
local opts re intpoints(24) intmethod(mvaghermite) nolog
if "`model'"=="pa" local opts pa corr(independent) vce(robust) tolerance(1e-12)
timer clear 1
timer on 1
if "`model'"=="cre" {
    foreach v in age tenure south {
        quietly egen double mean_`v' = mean(`v'), by(panel_id)
        local vars `vars' mean_`v'
    }
}
quietly `cmd' y `vars', `opts'
timer off 1
quietly timer list 1
display "ELAPSED_MS=" %23.17g (1000*r(t1))
display "N_USED=" e(N)
if "`model'"=="pa" {
    display "CONVERGED=" (e(rc)==0 & e(dif)<=e(tol))
}
else {
    display "CONVERGED=" e(converged)
    display "LL=" %23.17g e(ll)
    display "RHO=" %23.17g e(rho)
}
local i = 0
foreach v in _cons `vars' {
    display "BETA_`i'=" %23.17g _b[`v']
    display "SE_`i'=" %23.17g _se[`v']
    local ++i
}
