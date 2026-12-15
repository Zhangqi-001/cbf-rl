"""Process-local BLAS limits for the measured CPU control/adviser workloads."""
_controller=None


def limit(threads=1):
    global _controller
    from threadpoolctl import threadpool_limits,threadpool_info
    assert threads>=1
    _controller=threadpool_limits(limits=threads,user_api='blas')
    info=[x for x in threadpool_info() if x['user_api']=='blas']
    assert info and all(x['num_threads']==threads for x in info)
    return [dict(api=x['user_api'],library=x['internal_api'],threads=x['num_threads'],
        prefix=x['prefix']) for x in info]
