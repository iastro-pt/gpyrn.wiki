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
    n_eta3 = stats.uniform(20, 40-20)
    n_eta4 = stats.loguniform(0.1, 5)
    w_eta1 = stats.loguniform(0.1, 50)
    w_eta2 = stats.uniform(0, 100)
    jitt = stats.uniform(0, 1)

    def priors():
        return np.array([n_eta1.rvs(),n_eta2.rvs(), n_eta3.rvs(),
                         w_eta1.rvs(), w_eta2.rvs(), jitt.rvs()])

    def logPosterior(thetas):
        n1,n3,n4, w1,w2, j = thetas
        logprior = n_eta1.logpdf(n1)
        logprior += n_eta3.logpdf(n3)
        logprior += n_eta4.logpdf(n4)
        logprior += w_eta1.logpdf(w1)
        logprior += w_eta2.logpdf(w2)
        logprior += jitt.logpdf(j)
        if np.isinf(logprior):
            return -np.inf

        nodes = [covfunc.Periodic(n1, n3, n4)]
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

Once it his done we can start plotting a chain-plot to see the evolution of the chains in each iteration.

    fig, axes = plt.subplots(6, figsize=(7, 12), sharex=True)
    samples = sampler.get_chain()
    labels = ["$\eta_1$", "$\eta_3$", "$\eta_4$", "$\\theta_1$", "$\\theta_2$", "jitter"]
    for i in range(ndim):
        ax = axes[i]
        ax.plot(samples[:, :, i], "k", alpha=0.3)
        ax.set_xlim(0, len(samples))
        ax.set_ylabel(labels[i])
        ax.yaxis.set_label_coords(-0.1, 0.5)
    axes[-1].set_xlabel("step number");

<br/>

The result being

<p align="left">
<img width="700" height="1200" src="https://i.imgur.com/z8Eskda.png"> 
</p>

<br/>

These chains don't look very well behaved. It is clear things have not converged yet. However, for this example I will leave it as it is.

The next plot we can create is a corner plot to plot the 2D posterior distribution of our parameters.

    flat_samples = sampler.get_chain(discard=500, thin=10, flat=True)
    fig = corner.corner(flat_samples,labels=labels, color="k", bins = 50,
                        quantiles=[0.16, 0.5, 0.84], smooth=True, smooth1d=True, 
                        show_titles=True, plot_density=True, plot_contours=True,
                        fill_contours=True, plot_datapoints=False)

<br/>

And we will have a plot that looks like this

<p align="left">
<img width="1000" height="1000" src="https://i.imgur.com/kmSrNEH.png"> 
</p>

<br/>

Ideally we would have well behaved Gaussian-like distributions, but again, it is clear that this analysis has not converged. Still, I believe this example is enough to understand how to combine `gpyrn` with `emcee`. Not only that, with this example, it should be easy to adapt `gpyrn` to use with other packages like [`dynesty`](https://dynesty.readthedocs.io/en/latest/index.html) or [`zeus`](https://zeus-mcmc.readthedocs.io/en/latest/).



<br/>

***
