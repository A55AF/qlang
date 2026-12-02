# Deutsch's algorithm with the balanced oracle f(x) = x (U_f = CNOT)
# Start in |01>, apply H (x) H, the oracle, then H on the top qubit.
# Measuring q0 gives 1 for a balanced f and 0 for a constant f.
INITIALIZE R [01]
HH TENSOR H H
APPLY HH R
APPLY CNOT R         # oracle U_f |x,y> = |x, y XOR f(x)>
SELECT TOP R 0 1
APPLY H TOP
MEASURE TOP IS_BALANCED   # always 1
