class Optimizer:
    def __init__(self,params,lr : float):
        self.parameters = params
        self.lr = lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0

class SGD(Optimizer):
    def step(self):
        for p in self.parameters:
            p.data -= self.lr * p.grad