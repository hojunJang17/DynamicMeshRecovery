def adjust_config(options=None):
    if options.dataset.startswith('human'):
        options.nkeypoints = 24
        options.state_dim =  66
        options.fps = 10
        schedule = (2000, 1200, 1600) if options.dataset.endswith('partial') else (4000, 3000, 3500)
    elif options.dataset.startswith('hand'):
        options.nkeypoints = 21
        options.state_dim = 48
        options.fps = 5
        schedule = (2000, 1200, 1600)
    else:
        raise ValueError("Wrong Dataset Assignment!")

    # Values given on the command line have priority.
    for name, value in zip(('nepoch', 'firstdecay', 'seconddecay'), schedule):
        if getattr(options, name) is None:
            setattr(options, name, value)

    return options
