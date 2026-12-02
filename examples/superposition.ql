# Uniform superposition over 3 qubits: every outcome has probability 1/8
INITIALIZE R 3
HH TENSOR H H
HHH TENSOR HH H
APPLY HHH R
MEASURE R RES
