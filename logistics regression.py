import torch
#第一步
x_data = torch.Tensor([[1.0],[2.0],[3.0]])
y_data = torch.Tensor([[0],[0],[1]])

#第二步
class LogisticRegressionModel(torch.nn.Module):
    def __init__(self):
        super(LogisticRegressionModel,self).__init__()
        self.linear = torch.nn.Linear(1,1)

    def forward(self,x):
        y_pred = torch.sigmoid(self.linear(x))
        return y_pred

model = LogisticRegressionModel()
#第三步
#这里跟前面的MSE的区别就是在结尾加了一个激活函数
#在这里这个激活函数就是1/（e的-x次幂) + 1
criterion = torch.nn.BCELoss(size_average=False)
optimizer = torch.optim.SGD(model.parameters(),lr = 0.01)

#第四步
for epoch in range(10000):
    y_pred = model(x_data)
    loss = criterion(y_pred,y_data)
    print(epoch,loss.item())

    optimizer.zero_grad()
    #在这里loss函数的计算方式和在linear模型中的不一样
    #这里
    loss.backward()
    optimizer.step()

#第五步输出结果
print('w = ',model.linear.weight.item())
print('b = ',model.linear.bias.item())

x_test = torch.Tensor([[4.0]])
y_test = model(x_test)
#这里得到的应该是当x等于4时可能通过的概率，所以最后得出的y越接近1代表越好
#这里得到的线性模型不会和前面得到的那个一样
print('y_pred = ',y_test.item())