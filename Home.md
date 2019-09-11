Good practice
https://github.com/Burton2000/CS231n-2017/tree/master/assignment2

https://leonardoaraujosantos.gitbooks.io/artificial-inteligence/content/making_faster.html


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



def layernorm_forward(x, gamma, beta, ln_param):
    """
    Forward pass for layer normalization.
    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.
    
    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.
    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability
    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    out, cache = None, None
    eps = ln_param.get('eps', 1e-5)
    
    ###########################################################################
    # TODO: Implement the training-time forward pass for layer norm.          #
    # Normalize the incoming data, and scale and  shift the normalized data   #
    #  using gamma and beta.                                                  #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of  batch normalization, and inserting a line or two of  #
    # well-placed code. In particular, can you think of any matrix            #
    # transformations you could perform, that would enable you to copy over   #
    # the batch norm code and leave it almost unchanged?                      #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    
    pass
    N, D = x.shape
    #step 1 mean
    mu = 1./D * np.sum(x, axis = 1)
    #step2 variance var = np.sum((x-mu)**2, axis=1)/D
    #break down
    ##step2.1
    xmu = x - mu
    ##step2.2
    sq = xmu ** 2
    ##step2.3
    var = 1./D * np.sum(sq, axis = 1)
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
    out = gammax + beta
    #storage cache
    # Store intermediate results needed for backward pass.
    cache = {
        'x_minus_mean': xmu,
        'normalized_data': xhat,
        'gamma': gamma,
        'ivar': ivar,
        'sqrtvar': sqrtvar,
    }        

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache
    
    
def layernorm_backward(dout, cache):
    """
    Backward pass for layer normalization.
    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.
    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.
    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for layer norm.                       #
    #                                                                         #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of batch normalization. The hints to the forward pass    #
    # still apply!                                                            #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    pass
    N,D = dout.shape
    xhat = cache.get('normalized_data')
    gamma = cache.get('gamma')
    ivar = cache.get('ivar')
    xmu = cache.get('x_minus_mean')
    sqrtvar = cache.get('sqrtvar')

    #step4
    #step4.2: out = gammax + beta
    dgammax = 1.0 * dout
    dbeta = 1 * np.sum(dout, axis=1)
    ##step4.1: gammax = gamma * xhat
    dxhat = dgammax * gamma
    dgamma = np.sum(dgammax*xhat, axis=1)

    #step3 
    ##step3.3
    dxmu1=dxhat * ivar
    divar=np.sum(dxhat * xmu, axis=1)	
    ##step3.2
    dsqrtvar = divar*(-1/sqrtvar**2)
    ##step3.1
    dvar  = 0.5*(1/sqrtvar)*dsqrtvar

    #step2 
    ##step2.3
    dsq = 1/D*np.ones((N,D))*dvar
    ##step2.2	
    dxmu2 = 2*xmu*dsq
    ##step2.1
    dx1 = dxmu1 + dxmu2
    dmu = -1 * np.sum(dxmu1+dxmu2, axis=1)

    #step 1
    dx2 = 1. /D * np.ones((N,D)) * dmu

    #step0
    dx = dx1 + dx2
    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta
