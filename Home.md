Good practice
https://github.com/Burton2000/CS231n-2017/tree/master/assignment2


Understanding the backward pass through Batch Normalization Layer
https://kratzert.github.io/2016/02/12/understanding-the-gradient-flow-through-the-batch-normalization-layer.html

Layer Norm

https://mlexplained.com/2018/01/13/weight-normalization-and-layer-normalization-explained-normalization-in-deep-learning-part-2/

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
	
 
def dropout_forward(x, dropout_param):
  """
  Performs the forward pass for (inverted) dropout.
  Inputs:
  - x: Input data, of any shape
  - dropout_param: A dictionary with the following keys:
    - p: Dropout parameter. We drop each neuron output with probability p.
    - mode: 'test' or 'train'. If the mode is train, then perform dropout;
      if the mode is test, then just return the input.
    - seed: Seed for the random number generator. Passing seed makes this
      function deterministic, which is needed for gradient checking but not in
      real networks.
  Outputs:
  - out: Array of the same shape as x.
  - cache: A tuple (dropout_param, mask). In training mode, mask is the dropout
    mask that was used to multiply the input; in test mode, mask is None.
  """
  p, mode = dropout_param['p'], dropout_param['mode']
  if 'seed' in dropout_param:
    np.random.seed(dropout_param['seed'])

  mask = None
  out = None

  if mode == 'train':
    ###########################################################################
    # Implement the training phase forward pass for inverted dropout.         #
    # Store the dropout mask in the mask variable.                            #
    ###########################################################################
    mask = (np.random.rand(*x.shape) < p) / p
    out = x * mask
  elif mode == 'test':
    ###########################################################################
    # Implement the test phase forward pass for inverted dropout.             #
    ###########################################################################
    out = x

  cache = (dropout_param, mask)
  out = out.astype(x.dtype, copy=False)

  return out, cache


def dropout_backward(dout, cache):
  """
  Perform the backward pass for (inverted) dropout.
  Inputs:
  - dout: Upstream derivatives, of any shape
  - cache: (dropout_param, mask) from dropout_forward.
  """
  dropout_param, mask = cache
  mode = dropout_param['mode']
  
  dx = None
  if mode == 'train':
    ###########################################################################
    # Implement the training phase backward pass for inverted dropout.        #
    ###########################################################################
    dx = dout * mask
  elif mode == 'test':
    dx = dout
  return dx