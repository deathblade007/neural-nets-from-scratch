import random
from engine import Value

class Neuron:
    def __init__(self,nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))

    def __call__(self,x):
        out = sum((wi*xi for wi,xi in zip(self.w,x)),self.b)
        act = out.relu()
        return act

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self,nin,nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self,x):
        out = [n(x) for n in self.neurons]     
        return out

    def parameters(self):
        x = []
        for neuron in self.neurons:
            x += neuron.parameters()
        return x

class MLP:
    def __init__(self , nin : int , nout : list[int]):
        sz = [nin] + nout
        self.layers = [Layer(sz[i],sz[i+1]) for i in range(len(nout))]

    def __call__(self,x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        x = []
        for layer in self.layers:
            x += layer.parameters()
        return x