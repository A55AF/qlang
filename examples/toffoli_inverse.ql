# Toffoli flips the target only when both controls are 1; INVERSE undoes a circuit
INITIALIZE R [110]
APPLY TOFFOLI R      # |110> -> |111>
MEASURE R AFTER_TOFFOLI
INITIALIZE R2 [01]
C TENSOR H R_(pi/3)
B CONCAT CNOT C
BINV INVERSE B
APPLY B R2
APPLY BINV R2        # back to |01>
MEASURE R2 ROUND_TRIP
