import numpy as np
np.random.seed(0)#set random seed for reproducibility
#initialize variables
n=3
A=np.random.randn(n,n)#if we just type random,the program will ecounter an error,we need to add randn to notice that
x=np.random.randn(n,1)
#matrix mutiplication;analytical gradient
grad_ana=(A+A.T)@x

def f(x):
    return(x.T@A@x).item()



#==================
#numerical gradient
#==================
epsilon=1e-5
grad_num=np.zeros_like(x)

for i in range(n):
    x_plus=x.copy()
    x_minus=x.copy()


    x_plus[i,0]=x[i,0]+epsilon
    x_minus[i,0]=x[i,0]-epsilon
#use interpolation(chazhi) to calculate the partial_derivative
    partial_derivative=(f(x_plus)-f(x_minus))/(2*epsilon)
#store the partials into correspond positions in numerical gradient vector    
    grad_num[i,0]=partial_derivative

#=================================================
#compare 2 results to verify we get a right answer
#=================================================
print(x),print(f(x))
print('Analytical gradient is:',grad_ana)
print('Numerical gradient is:',grad_num)
