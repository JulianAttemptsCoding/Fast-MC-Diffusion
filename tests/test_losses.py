import torch
from zdc_fastmc.losses import weighted_hit_bce,positive_log_normal_nll,gaussian_kl,kl_warmup_beta

def test_losses_finite_and_grad():
    logits=torch.randn(4,10,requires_grad=True); hit=torch.rand(4,10)>.7
    a=weighted_hit_bce(logits,hit)
    mu=torch.randn(4,10,requires_grad=True); ls=torch.zeros(4,10,requires_grad=True); e=torch.rand(4,10)+.01
    b=positive_log_normal_nll(mu,ls,e,hit)
    (a+b).backward(); assert torch.isfinite(a+b)

def test_gaussian_kl_zero_when_equal():
    mu=torch.randn(4,16); sigma=torch.rand(4,16)+0.1
    kl=gaussian_kl(mu,sigma,mu,sigma)
    assert torch.allclose(kl, torch.zeros(4), atol=1e-5)

def test_gaussian_kl_positive_and_matches_closed_form():
    mu_q=torch.zeros(1,1); sigma_q=torch.ones(1,1)
    mu_p=torch.zeros(1,1); sigma_p=torch.full((1,1),2.0)
    kl=gaussian_kl(mu_q,sigma_q,mu_p,sigma_p)
    # KL(N(0,1)||N(0,4)) = log(2) + (1+0)/(2*4) - 0.5
    import math
    expected=math.log(2)+1/8-0.5
    assert torch.allclose(kl, torch.tensor([[expected]]).squeeze(), atol=1e-5)
    assert (kl>=0).all()

def test_kl_warmup_beta_monotonic_and_bounded():
    total=1000
    b0=kl_warmup_beta(0,total,0.2)
    bmid=kl_warmup_beta(100,total,0.2)
    bend=kl_warmup_beta(1000,total,0.2)
    assert b0==0.0
    assert 0.0<bmid<1.0
    assert bend==1.0
