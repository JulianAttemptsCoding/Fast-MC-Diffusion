import torch
from zdc_fastmc.model import ZDCFastMC
from zdc_fastmc.physics import NEUTRON_MASS_GEV

def test_sample_contract_and_stochasticity():
    e=100.; p=(e*e-NEUTRON_MASS_GEV**2)**.5; p4=torch.tensor([[e,0.,0.,p]])
    m=ZDCFastMC(hcal_width=16,message_blocks=1); a=m.sample(p4,seed=1); b=m.sample(p4,seed=2)
    a.validate(); assert not torch.equal(a.hcal_gev,b.hcal_gev)
    assert torch.allclose(a.total_gev, a.ecal_gev.sum(1)+a.hcal_gev.sum((1,2)))

def test_teacher_forced_kl_shape_and_finite():
    n=2; e=torch.tensor([50.,150.]); p=torch.sqrt(e*e-NEUTRON_MASS_GEV**2)
    p4=torch.stack([e,torch.zeros(n),torch.zeros(n),p],1)
    ecal=torch.rand(n,400)*.01; hcal=torch.rand(n,64,100)*.001; hcal[:,-1,90:]=0
    m=ZDCFastMC(hcal_width=16,message_blocks=1)
    out=m.teacher_forced(p4,ecal,hcal)
    assert out.kl_per_layer.shape==(n,65)
    assert torch.isfinite(out.kl_per_layer).all()
    assert (out.kl_per_layer>=-1e-4).all()

def test_scheduled_sampling_runs_and_differs_from_pure_teacher_forcing():
    n=3; e=torch.tensor([50.,120.,200.]); p=torch.sqrt(e*e-NEUTRON_MASS_GEV**2)
    p4=torch.stack([e,torch.zeros(n),torch.zeros(n),p],1)
    ecal=torch.rand(n,400)*.01; hcal=torch.rand(n,64,100)*.001; hcal[:,-1,90:]=0
    m=ZDCFastMC(hcal_width=16,message_blocks=1)
    gen=torch.Generator().manual_seed(0)
    out_tf=m.teacher_forced(p4,ecal,hcal,generator=torch.Generator().manual_seed(0),true_context_prob=1.0)
    out_ss=m.teacher_forced(p4,ecal,hcal,generator=gen,true_context_prob=0.0)
    assert out_ss.hcal_hit_logits.shape==out_tf.hcal_hit_logits.shape
    assert torch.isfinite(out_ss.hcal_hit_logits).all()
    assert torch.isfinite(out_ss.hcal_alpha_raw).all()
    # with true_context_prob=0 every layer after the first conditions on self-generated
    # context, so outputs must differ from pure teacher forcing (same seed, same inputs)
    assert not torch.allclose(out_ss.hcal_hit_logits[:,5], out_tf.hcal_hit_logits[:,5])

def test_scheduled_sampling_gradient_flows():
    n=2; e=torch.tensor([80.,160.]); p=torch.sqrt(e*e-NEUTRON_MASS_GEV**2)
    p4=torch.stack([e,torch.zeros(n),torch.zeros(n),p],1)
    ecal=torch.rand(n,400)*.01; hcal=torch.rand(n,64,100)*.001; hcal[:,-1,90:]=0
    m=ZDCFastMC(hcal_width=16,message_blocks=1)
    out=m.teacher_forced(p4,ecal,hcal,true_context_prob=0.5)
    loss=out.hcal_hit_logits.sum()+out.hcal_alpha_raw.sum()+out.profile_log_prob.sum()
    loss.backward()
    grads=[p.grad for p in m.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)
