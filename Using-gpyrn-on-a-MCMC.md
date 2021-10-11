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

On this example I have imported some new packages. The two more important are [`emcee`](https://emcee.readthedocs.io/en/stable/) and  [`corner`](https://corner.readthedocs.io/en/latest/) packages. 

[`emcee`](https://emcee.readthedocs.io/en/stable/) is a python package that implements the affine invariant Markov chain Monte Carlo (MCMC) ensemble sampler. 

The [`corner`](https://corner.readthedocs.io/en/latest/) package will be use to create the corner plots with the posterior distributions obtain on our analysis.

<br/>

I will now define a lot of things without much of a explanation

    #Priors
    n_eta1 = stats.loguniform(0.1, 50)
    n_eta2 = stats.uniform(0, 50)
    n_eta3 = stats.uniform(20, 40)
    w_eta1 = stats.loguniform(0.1, 50)
    w_eta2 = stats.uniform(0, 50)
    jitt = stats.uniform(0, 1)

    def priors():
        return np.array([n_eta1.rvs(),n_eta2.rvs(), n_eta3.rvs(),
                         w_eta1.rvs(), w_eta2.rvs(), jitt.rvs()])

    def logPosterior(thetas):
        n1,n2,n3, w1,w2, j = thetas
        logprior = n_eta1.logpdf(n1)
        logprior += n_eta2.logpdf(n2)
        logprior += n_eta3.logpdf(n3)
        logprior += w_eta1.logpdf(w1)
        logprior += w_eta2.logpdf(w2)
        logprior += jitt.logpdf(j)
        if np.isinf(logprior):
            return -np.inf

        nodes = [covfunc.Periodic(n1, n2, n3)]
        weight = [covfunc.SquaredExponential(w1, w2)]
        means = [meanfunc.Constant(0)]
        jitter = [j]
        elbo, m, v = GPRN.ELBOcalc(nodes, weight, means, jitter, iterations=5000, mu='init', var='init')
        logposterior = logprior + elbo
        return logposterior

    ndim = priors().size 
    nwalkers = 2*ndim
    pool = Pool(8)
    sampler = emcee.EnsembleSampler(nwalkers, ndim, logPosterior, pool=pool)                             
    p0=[priors() for i in range(nwalkers)]
    sampler.run_mcmc(p0, 5000, progress=True)

<br/>

I am basically defining everything necessary to run `gpyrn` on `emcee`. If you did everything correctly the emcee will run for 5000 iterations while printing it as 

     14%|█▍        | 721/5000 [03:13<16:46,  4.25it/s]

<br/>

***
