# cs231n
https://leonardoaraujosantos.gitbooks.io/artificial-inteligence/content/making_faster.html
http://cs231n.stanford.edu/syllabus.html
 
# python 

## !2 online
https://paiza.io/projects/xl18WTXLEQaSYlEDYOsCNg?language=python3


## !2 transpose and reshape
https://docs.scipy.org/doc/numpy/reference/generated/numpy.matrix.transpose.html

import numpy as np
x = np.arange(81).reshape((3,3,3,3));
x_t = x.transpose((0, 2, 3, 1));
x_flat = x_t.reshape(-1, x.shape[1]);


#  Normalization types
## Layer Normalization Explained
https://mlexplained.com/2018/01/13/weight-normalization-and-layer-normalization-explained-normalization-in-deep-learning-part-2/



#  source code
https://kratzert.github.io/2016/02/12/understanding-the-gradient-flow-through-the-batch-normalization-layer.html
https://melfm.github.io/posts/2018-08-Understanding-Normalization/
https://github.com/Burton2000/CS231n-2017/tree/master/assignment2





Good practice
https://github.com/Burton2000/CS231n-2017/tree/master/assignment2

https://leonardoaraujosantos.gitbooks.io/artificial-inteligence/content/making_faster.html


Understanding the backward pass through Batch Normalization Layer
https://kratzert.github.io/2016/02/12/understanding-the-gradient-flow-through-the-batch-normalization-layer.html

Layer Norm

https://mlexplained.com/2018/01/13/weight-normalization-and-layer-normalization-explained-normalization-in-deep-learning-part-2/

https://melfm.github.io/posts/2018-08-Understanding-Normalization/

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



CNN

https://leonardoaraujosantos.gitbooks.io/artificial-inteligence/content/convolution_layer.html

def conv_forward_naive(x, w, b, conv_param):
    """
    A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input. 
        

    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the convolutional forward pass.                         #
    # Hint: you can use the function np.pad for padding.                      #
    ###########################################################################
    pass
	N, C, H, W = x.shape()
	#10, 3, 5, 5
	F, C, HH, WW = w.shape()
	#2, 3, 3, 3
	
	P = conv_param["pad"]
	#1
	S = conv_param["stride"]
	#2
	
	# Size of the output
    H2 = 1 + (H + 2 * P - HH) / S
	#3	= 1+(5+2*1-3)/2
    W2 = 1 + (W + 2 * P - WW) / S
	#3	= 1+(5+2*1-3)/2
	
	
	#H2= 1 + (H + 2 * P − C )/S 
	#   = 1 + (5+2*1-3)/2
	#W2= 1 + (W + 2 * P − C )/S 
	
	# Add padding to each image
	x_pad = np.pad(x, ((0,), (0,), (P,), (P,)), 'constant')
	
	#out = W2×H2×D2
	out = np.zeros((N, F, H2, W2))

    for n in range(N):  # First, iterate over all the images
        for f in range(F):  # Second, iterate over all the kernels
            for k in range(H2):
                for l in range(W2):
                    out[n, f, k, l] = np.sum(
                        x_pad[n, :, k * S:k * S + HH, l * S:l * S + WW] * w[f, :]) + b[f]
						
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the convolutional backward pass.                        #
    ###########################################################################
    pass
	    x, w, b, conv_param = cache
    P = conv_param['pad']
    x_pad = np.pad(x, ((0,), (0,), (P,), (P,)), 'constant')

    N, C, H, W = x.shape
    F, C, HH, WW = w.shape
    N, F, H2, W2 = dout.shape
    S = conv_param['stride']

    # For dw: Size (C,HH,WW)
    # Brut force love the loops !
    dw = np.zeros((F, C, HH, WW))
    for fprime in range(F):
        for cprime in range(C):
            for i in range(HH):
                for j in range(WW):
                    sub_xpad = x_pad[:, cprime, i:i + H2 * S:S, j:j + W2 * S:S]
                    dw[fprime, cprime, i, j] = np.sum(
                        dout[:, fprime, :, :] * sub_xpad)

    # For db : Size (F,)
    db = np.zeros((F))
    for fprime in range(F):
        db[fprime] = np.sum(dout[:, fprime, :, :])

    dx = np.zeros((N, C, H, W))
    for nprime in range(N):
        for i in range(H):
            for j in range(W):
                for f in range(F):
                    for k in range(H2):
                        for l in range(W2):
                            mask1 = np.zeros_like(w[f, :, :, :])
                            mask2 = np.zeros_like(w[f, :, :, :])
                            if (i + P - k * S) < HH and (i + P - k * S) >= 0:
                                mask1[:, i + P - k * S, :] = 1.0
                            if (j + P - l * S) < WW and (j + P - l * S) >= 0:
                                mask2[:, :, j + P - l * S] = 1.0
                            w_masked = np.sum(
                                w[f, :, :, :] * mask1 * mask2, axis=(1, 2))
	dx[nprime, :, i, j] += dout[nprime, f, k, l] * w_masked
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """
    A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here. Output size is given by 

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the max-pooling forward pass                            #
    ###########################################################################
    pass
	    # Grab the pooling parameters.
    pool_height = pool_param.get('pool_height')
    pool_width = pool_param.get('pool_width')
    stride = pool_param.get('stride')

    N, C, H, W = x.shape

    # Calculate output spatial dimensions.
    out_H = np.int(((H - pool_height) / stride) + 1)
    out_W = np.int(((W - pool_width) / stride) + 1)

    # Initialise output.
    out = np.zeros([N, C, out_H, out_W])

    # Naive maxpool for loop.
    for n in range(N):  # For each image.
        for c in range(C):  # For each channel
            for j in range(out_H):  # For each output row.
                for i in range(out_W):  # For each output col.
                    out[n, c, j, i] = np.max(x[n,c, j*stride:j*stride+pool_height, i*stride:i*stride+pool_width])
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    dx = None
    ###########################################################################
    # TODO: Implement the max-pooling backward pass                           #
    ###########################################################################
    pass
	# Grab the pooling parameters.
    x, pool_param = cache
    pool_height = pool_param.get('pool_height')
    pool_width = pool_param.get('pool_width')
    stride = pool_param.get('stride')

    N, C, H, W = x.shape
    _, _, dout_H, dout_W = dout.shape

    # Initialise dx to be same shape as maxpool input x.
    dx = np.zeros_like(x)

    # Naive loop to backprop dout through maxpool layer.
    for n in range(N):  # For each image.
        for c in range(C):  # For each channel
            for j in range(dout_H):  # For each row of dout.
                for i in range(dout_W):  # For each col of dout.

                    # Using argmax get the linear index of the max of each patch.
                    max_index = np.argmax(x[n,c, j*stride:j*stride+pool_height, i*stride:i*stride+pool_width])
                    # Using unravel_index convert this linear index to matrix coordinate.
                    max_coord = np.unravel_index(max_index, [pool_height,pool_width])
                    # Only backprop the dout to the max location.
                    dx[n,c, j*stride:j*stride+pool_height, i*stride:i*stride+pool_width][max_coord] = dout[n, c, j, i]
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx
