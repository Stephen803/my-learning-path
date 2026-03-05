import random as rd
#=======================================
#handwritten stochastic gradient descent
#=======================================
x_data=[1.0,2.0,3.0,4.0,5.0]
y_data=[5.0,8.0,11.0,14.0,17.0]
#==========================
#prepare for trainning data
#==========================
w=0.0
b=0.0
learning_rate=0.05
epochs=100

for epoch in range(epochs):
    #shufftle the x_data
    dataset=list((zip(x_data,y_data)))
    rd.shuffle(dataset)
    
    for x_i,y_i in dataset:
        #transfer forward,calculate cuttrent prediction 
        y_pred=w*x_i+b
        #calculate the deviation between prediction and the real value
        error=y_pred-y_i
        #calculate the gradient(according to the partial derivative formula of loss funcition in "Deep learning")
        grad_w=2*error*x_i
        grad_b=2*error
        #refresh the parameters(towarding the counter direction of the gradient)
        w=w-learning_rate*grad_w
        b=b-learning_rate*grad_b
print(w,b)