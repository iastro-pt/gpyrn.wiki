The `gpyrn` was made with the objective of analyzing radial velocity data together with activity indicators. As such an important example to have is one where we do a analysis of two datasets.

<br/>

Again using ipython. We start by importing everything we will need

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    from gpyrn import meanfield, covfunc, meanfunc

<br/>

Main difference now is that instead of one dataset we will create two

    time = np.linspace(0, 100, 25)
    y1 = 20*np.sin(2*np.pi*time / 31)
    y1err = np.random.rand(25)
    y2 = 25*np.sin(2*np.pi*time / 31 + 0.5*np.pi)
    y2err = np.random.rand(25)

<br/>

Is just two simple sine waves out of phase, the plot should be something like

<p align="left">
<img width="700" height="400" src="https://i.imgur.com/zfUoP2K.png"> 
</p>

<br/>

Having them we now create our gprn. Now things get a bit trickier. We now have two datasets, generalizing for n datasets, the order you add them to the gprn is `time, y1, y1err, y2, y2err, ..., yn, ynerr`. In our case we do

    gprn = meanfield.inference(1, time, y1, y1err, y2, y2err)

<br/>

Now we need to define the nodes and weights accordingly. We will keep using one node but the number of weights is always #nodeX#datasets. That means we will now have two weights. We will also have two mean functions and two jitters (one for each dataset).

    nodes = [covfunc.Periodic(1, 31, 0.5)]
    weight = [covfunc.SquaredExponential(20, 5), covfunc.SquaredExponential(25, 10)]
    means = [meanfunc.Constant(0), meanfunc.Constant(0)]
    jitter = [0.5, 0.25]

<br/>

The order you write the weights, means and jitter is important! For this example (1 node only) the first weight connects to the first dataset, the second weight connects to the second dataset. The same goes for the means and jitters. 

If you had a third dataset you would need a third weight that would connect to it.


<br/>

Now that we have all set, let us calculate the elbo

    elbo, m, v = gprn.ELBOcalc(nodes, weight, means, jitter, iterations=5000, mu='init', var='init')
    print('ELBO =', elbo)


<br/>

You should get something like

    ELBO = -1138.5007722156972

<br/>

You can, of course, also calculate its predictive mean

tstar = np.linspace(time.min(), time.max(), 5000)
a, _, _ = gprn.Prediction(nodes, weight, means, jitter, tstar, m, v, variance=True)

<br/>

And then plot it like in the 