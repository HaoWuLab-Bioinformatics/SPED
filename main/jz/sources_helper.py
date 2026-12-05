import numpy as np,torch
def edges(sim,k=20,threshold=.4):
 src=[];dst=[];weight=[]
 for i in range(len(sim)):
  order=np.lexsort((np.arange(len(sim)),-sim[i]))[:min(k+1,len(sim))]
  for j in order:
   if sim[i,j]>=threshold:src.append(i);dst.append(int(j));weight.append(float(sim[i,j]))
 return torch.tensor([src,dst],dtype=torch.long),torch.tensor(weight,dtype=torch.float32)
