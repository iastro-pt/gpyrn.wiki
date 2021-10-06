How I will show you a quick example of what gpyrn can do...

<br/>

Let us imagine you are in you are in ipython. 

To start lets import everything we will need, that is `numpy`, `matplotlib`, and of course our `gpyrn`:

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    from gpyrn import meanfield, covfunc, meanfunc

<br/>

Now we need some data to analyze, I will not do anything fancy, a simple sine wave and some random errors will do: 

    time = np.linspace(0, 100, 25)
    y1 = 20*np.sin(2*np.pi*time / 31)
    y1err = np.random.rand(25)

<br/> 

If you plot it

    plt.figure()
    plt.errorbar(time, y1, y1err, fmt='ob', markersize=7, label='y1')
    plt.errorbar(time, y2, y2err, fmt='or', markersize=7, label='y2')
    plt.xlabel('Time (days)')
    plt.ylabel('Measurements')
    plt.legend(loc='upper right', facecolor='white', framealpha=1, edgecolor='black')
    plt.grid(which='major', alpha=0.5)

It should be something like this 


<br/>

