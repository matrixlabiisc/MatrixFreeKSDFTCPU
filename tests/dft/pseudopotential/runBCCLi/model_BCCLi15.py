import numpy
import math

# Model parameters
# BCC Mo 127
b = 8
n_sb = 1
c = 2
n_p = 9
n_q = 9
nsp_BCCLi = 4
n_atoms_BCCLi = 15
n_sp = 0 #nsp_BCCLi*n_atoms_BCCLi
n_c = 3872
n_Dofs = 2134529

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

matrixFree_Real_Flops = 2*c*b*n_sb*(n_po*(n_q + 2) + n_qo*(n_p + 2))*(n_p2+n_p*n_q+n_q2) + 6*c*b*n_sb*n_qo*n_q2*(2*n_q + 5) + 2*n_q3 + 5*c*b*n_sb*n_p3 + 39*c*b*n_sb*n_q3 + math.ceil((c*b*n_sb*(8*n_p3 + 3)*n_sp + 3*c*b*n_sb*n_Dofs)/n_c)
matrixFree_Real_Bytes = 8*c*b*n_sb*(7*n_p3 + 3*n_sp + math.ceil(2*n_sp/n_c)) + 32*(n_p3 + n_q3) + 8*c*n_p3*n_sp + 80

cellMatrix_Real_Flops = 3*b*n_sb*n_p3*(4*n_p3 + c) + 6*b*n_sb*(4*n_p3 + 1)*n_sp/n_c + 3*c*b*n_sb*n_Dofs/n_c
cellMatrix_Real_Bytes = 8*n_p3*(c*n_p3 + 3) + 8*c*b*n_sb*(5*n_p3 + 3*n_sp + math.ceil(2*n_sp/n_c)) + 8*c*n_p3*n_sp + math.ceil(16*c*b*n_sb*n_Dofs/n_c)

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
