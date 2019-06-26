Good practice
https://github.com/Burton2000/CS231n-2017/tree/master/assignment2


Understanding the backward pass through Batch Normalization Layer
https://kratzert.github.io/2016/02/12/understanding-the-gradient-flow-through-the-batch-normalization-layer.html



import numpy as np
def batchnorm_forward(x, gamma, beta, eps):
    N, D = x.shape
    #step 1 mean	
    mu = np.sum(x, axis = 0)/N
	
    #step2 variance var = np.sum((x-mu)**2, axis=0)/N
	#break down
	##step2.1
	xmu = x - mu
	##step2.2
	sq = xmu ** 2
	##step2.3
	var = 1./N * np.sum(sq, axis = 0)
	
    #step3 norm : xhat = (x - mu)/np.sqrt(var+eps)
	#break down
	#step 3.1
	sqrtvar = np.sqrt(var+eps)
	#step 3.2
	ivar=1./sqrtvar
	#step 3.3
	xhat = xmu * ivar
	
    #step4 y = gamma * xnorm + beta
	#break down
	#step4.1
	gammax = gamma * xhat
	#step4.2
	y = gammax + beta
	
	#storage cache
    cache = (xhat,gamma,xmu,ivar,sqrtvar,var,eps)
    return y, cache


def batchnorm_backward(dy, cache):
	N, D = N,D = dy.shape
	xhat,gamma,xmu,ivar,sqrtvar,var,eps = cache
	
	#step4
    #step4.2: y = gammax + beta
    dgammax = 1.0 * dy
    dbeta = 1 * np.sum(dy, axis=0)
    ##step4.1: gammax = gamma * xhat
    dxhat = dgammax * gamma
    dgamma = np.sum(dgammax*xhat, axis=0)
	
    #step3 
    ##step3.3
	dxmu1=dxhat * ivar
	divar=np.sum(dxhat * xmu, axis=0)	
    ##step3.2
	dsqrtvar = divar*(-1/sqrtvar**2)
    ##step3.1
	dvar  = 0.5*(1/np.sqrt(var+eps))*dsqrtvar
	
	#step2 
	##step2.3
	dsq = 1/N*np.ones((N,D))*dvar
	##step2.2	
	dxmu2 = 2*xmu*dsq
	##step2.1
	dx1 = dxmu1 + dxmu2
	dmu = -1 * np.sum(dxmu1+dxmu2, axis=0)
	
	#step 1
	dx2 = 1. /N * np.ones((N,D)) * dmu
	
	#step0
	dx = dx1 + dx2
    return dx, dgamma, dbeta
	
 
