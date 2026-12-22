"""Optional fold subsets, running the frozen estimator unchanged."""
import experiment as exp
import sys
d,folds=exp.data()
subset={k:v for k,v in folds.items() if k in sys.argv[1:]}
assert subset
exp.data=lambda:(d,subset)
exp.fit()
