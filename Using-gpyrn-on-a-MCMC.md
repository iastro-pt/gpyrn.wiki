As previously let us start by importing the necessary packages and create our data

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    from gpyrn import meanfield, covfunc, meanfunc
    import emcee
    import corner
    
    time = np.linspace(0, 100, 25)
    y1 = 20*np.sin(2*np.pi*time / 31)
    y1err = np.random.rand(25)

<br/>

On this example I'm importing two new packages. [`emcee`](https://emcee.readthedocs.io/en/stable/) is a python package that implements the affine invariant Markov chain Monte Carlo (MCMC) ensemble sampler. The [`corner`](https://corner.readthedocs.io/en/latest/) package will be use to create the corner plots with the posterior distributions obtain on our analysis.


<br/>

***
