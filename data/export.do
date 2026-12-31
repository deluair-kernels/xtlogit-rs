display c(stata_version)
webuse nlswork, clear
describe
summarize union age tenure south
keep idcode year union age tenure south
sort idcode year
format tenure %21.17g
export delimited using data/nlswork.csv, datafmt nolabel replace
