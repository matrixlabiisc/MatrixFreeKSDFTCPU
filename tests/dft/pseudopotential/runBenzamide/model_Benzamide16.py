import numpy
import math

# Model parameters
# Al 147
b = 8
n_sb = 2
n_p = 9
n_q = 9
nsp_C = 4
nsp_H = 3
nsp_N = 4
nsp_O = 5
n_atoms_C = 7
n_atoms_H = 7
n_atoms_N = 1
n_atoms_O = 1
n_sp = 0 #(nsp_C*n_atoms_C) + (nsp_H*n_atoms_H) + (nsp_N*n_atoms_N) + (nsp_O*n_atoms_O)
n_c = 7027
n_Dofs = 3829582

SP_Peak = 3.839
BW_peak = 0.2488

n_po = math.floor(n_p / 2)
n_pe = math.ceil(n_p / 2)
n_qo = math.floor(n_q / 2)
n_qe = math.ceil(n_q / 2)

n_p2 = n_p * n_p
n_q2 = n_q * n_q
n_p3 = n_p2 * n_p
n_q3 = n_q2 * n_q

matrixFree_Real_Flops = 2*b*n_sb*(n_po*(n_q + 2) + n_qo*(n_p+2))*(n_p2 + n_p*n_q + n_q2) + 6*b*n_sb*n_qo*n_q2*(2*n_q + 5) + 2*n_q3 + 5*b*n_sb*n_p3 + 34*b*n_sb*n_q3 + math.ceil((b*n_sb*(4*n_p3 + 1)*n_sp + 3*b*n_sb*n_Dofs)/n_c)
matrixFree_Real_Bytes = 8*b*n_sb*(7*n_p3 + 3*n_sp + math.ceil(2*n_sp/n_c)) + 32*(n_p3 + n_q3) + 8*n_p3*n_sp + 80

cellMatrix_Real_Flops = b*n_sb*n_p3*(2*n_p3 + 3) + math.ceil((b*n_sb*(4*n_p3 + 1)*n_sp + 3*b*n_sb*n_Dofs)/n_c)
cellMatrix_Real_Bytes = 8*n_p3*(n_p3 + 3) + 8*b*n_sb*(5*n_p3 + 3*n_sp + math.ceil(2*n_sp/n_c)) + 8*n_p3*n_sp + math.ceil(16*b*n_sb*n_Dofs/n_c)

flops_ratio = cellMatrix_Real_Flops / matrixFree_Real_Flops


AI_MF = matrixFree_Real_Flops / matrixFree_Real_Bytes
SP_MF = min(SP_Peak, BW_peak * AI_MF)

AI_CM = cellMatrix_Real_Flops / cellMatrix_Real_Bytes
SP_CM = min(SP_Peak, BW_peak * AI_CM)

speedup = (SP_MF / SP_CM) * (cellMatrix_Real_Flops / matrixFree_Real_Flops)

print("Matrix-Free Real AI: ", AI_MF)
print("Matrix-Free Real SP: ", SP_MF)

print("Cell-Matrix Real AI: ", AI_CM)
print("Cell-Matrix Real SP: ", SP_CM)

print("Flops Ratio: ", flops_ratio)
print("Speedup: ", speedup)
