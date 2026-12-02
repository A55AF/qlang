# Phase interference: H R_(pi) H = H Z H = X, so |0> -> |1> with certainty
INITIALIZE R 1
A CONCAT R_(pi) H    # matrix product R_(pi) * H  (H acts first)
U CONCAT H A         # H * R_(pi) * H
APPLY U R
MEASURE R RES        # always 1
