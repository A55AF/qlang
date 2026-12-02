# Measuring one half of a Bell pair collapses the other half
INITIALIZE R 2
HI TENSOR H I
APPLY HI R
APPLY CNOT R
SELECT Q0 R 0 1
SELECT Q1 R 1 1
MEASURE Q0 FIRST     # random 0 or 1
MEASURE Q1 SECOND    # always equal to FIRST
