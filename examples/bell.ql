# Bell state (|00> + |11>)/sqrt(2): H on qubit 0, then CNOT (control q0, target q1)
INITIALIZE R 2
HI TENSOR H I
APPLY HI R
APPLY CNOT R
MEASURE R RES        # always 00 or 11, each ~50%
