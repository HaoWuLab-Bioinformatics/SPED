from torch import nn

class SPED(nn.Module):
    def __init__(self,n):
        super().__init__();self.embedding=nn.Embedding(n,64)
        self.decoder=nn.Sequential(nn.Linear(64,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,2000))
    def forward(self,design,ref):
        effects=self.decoder(self.embedding.weight)
        return ref+design@effects
