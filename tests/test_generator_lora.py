import copy
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from md_cell_diff.generator_lora import (install_lora, lora_parameters, lora_named_parameters,
    lora_state_dict, load_lora_state_dict, base_state_dict, freeze_backbone_eval, UnsupportedLoRATarget)


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.to_q, self.to_k, self.to_v = (nn.Linear(d,d) for _ in range(3))
        self.to_out = nn.Linear(d,d)
        self.dropout = nn.Dropout(.4)
    def forward(self,x):
        q,k,v=self.to_q(x),self.to_k(x),self.to_v(x)
        return self.to_out(self.dropout(torch.softmax(q@k.transpose(-1,-2)/x.shape[-1]**.5,-1)@v))
class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.attn1=Attention(d);self.only_cross_attention=False
    def forward(self,x):return x+self.attn1(x)
class DiT(nn.Module):
    def __init__(self,n=5,d=16):
        super().__init__();self.config=SimpleNamespace(num_layers=n,cross_attention_dim=None)
        self.transformer_blocks=nn.ModuleList([Block(d) for _ in range(n)])
    def forward(self,x):
        for b in self.transformer_blocks:x=b(x)
        return x


def test_zero_lora_rounding_aliases_rng_and_optimizer_membership():
    torch.manual_seed(10);m=DiT().eval();x=torch.randn(2,7,16)
    original=m(x).detach();base={n:p for n,p in m.named_parameters()};rng=torch.random.get_rng_state().clone()
    report=install_lora(m,seed=17)
    assert report['selected_block_indices']==[3,4]
    assert report['ordered_module_paths']==[f'transformer_blocks.{i}.attn1.{p}' for i in (3,4) for p in ('to_q','to_v')]
    assert report['trainable_parameters']==4*8*(16+16)
    assert torch.equal(torch.random.get_rng_state(),rng)
    assert torch.equal(m(x),original)
    assert all(dict(m.named_parameters())[n] is p for n,p in base.items())
    assert set(base_state_dict(m))==set(base)
    assert {id(p) for p in lora_parameters(m)}=={id(p) for p in m.parameters() if p.requires_grad}
    assert all(not mod.training for mod in m.modules())
    assert all(torch.count_nonzero(p)>0 if n.endswith('lora_A') else torch.count_nonzero(p)==0 for n,p in lora_named_parameters(m))


def test_gradients_updates_k_unchanged_and_save_reload():
    torch.manual_seed(40);plain=DiT(n=4);m=copy.deepcopy(plain);report=install_lora(m,seed=21)
    bridge=nn.Linear(9,16);x=bridge(torch.randn(2,5,9));before={n:t.clone() for n,t in base_state_dict(m).items()}
    opt=torch.optim.AdamW(list(bridge.parameters())+lora_parameters(m),lr=.002)
    loss=m(x).square().mean();loss.backward()
    assert torch.isfinite(loss)
    assert bridge.weight.grad.abs().sum()>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in lora_named_parameters(m) if n.endswith('lora_B'))
    assert all(p.grad is None for n,p in m.named_parameters() if n in before)
    opt.step();opt.zero_grad()
    for n,t in base_state_dict(m).items():assert torch.equal(t,before[n])
    x2=bridge(torch.randn(2,5,9));loss2=m(x2).square().mean();loss2.backward()
    assert any(p.grad.abs().sum()>0 for n,p in lora_named_parameters(m) if n.endswith('lora_A'))
    state=lora_state_dict(m);reloaded=copy.deepcopy(plain);install_lora(reloaded,seed=999);load_lora_state_dict(reloaded,state)
    assert torch.equal(m(x2),reloaded(x2))
    assert not torch.equal(m(x2),plain.eval()(x2))
    assert all(p.device.type=='cpu' for p in state.values())


def test_fails_loudly_before_mutating_targets():
    m=DiT();del m.transformer_blocks[4].attn1.to_v
    with pytest.raises(UnsupportedLoRATarget):install_lora(m)
    assert not lora_parameters(m)
    m=DiT();m.transformer_blocks[3].attn1.fused_projections=True
    with pytest.raises(UnsupportedLoRATarget):install_lora(m)
    m=DiT();m.config.cross_attention_dim=128
    with pytest.raises(UnsupportedLoRATarget):install_lora(m)
    with pytest.raises(UnsupportedLoRATarget):install_lora(DiT(),rank=4)


def test_load_checks_names_shape_dtype_finite_and_explicit_eval():
    m=DiT();install_lora(m);state=lora_state_dict(m)
    with pytest.raises(UnsupportedLoRATarget):load_lora_state_dict(m,{})
    key=next(iter(state));bad=dict(state);bad[key]=torch.ones(1)
    with pytest.raises(UnsupportedLoRATarget):load_lora_state_dict(m,bad)
    bad=dict(state);bad[key]=state[key].double()
    with pytest.raises(UnsupportedLoRATarget):load_lora_state_dict(m,bad)
    bad=dict(state);bad[key]=state[key]*float('nan')
    with pytest.raises(UnsupportedLoRATarget):load_lora_state_dict(m,bad)
    m.train();freeze_backbone_eval(m)
    assert all(not mod.training for mod in m.modules())
    assert all(p.requires_grad for p in lora_parameters(m))


def test_installed_diffusers_image_attention_processor_uses_wrapped_qv():
    from diffusers.models.attention_processor import Attention as ActualAttention
    m=DiT(n=4)
    for b in m.transformer_blocks:
        b.attn1=ActualAttention(query_dim=16,heads=2,dim_head=8,dropout=0.,bias=True)
    m.eval();x=torch.randn(1,5,16);before=m(x).detach()
    report=install_lora(m)
    assert all(r['processor_class']=='AttnProcessor2_0' for r in report['modules'])
    assert torch.equal(m(x),before)
    loss=m(x).square().mean();loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in lora_named_parameters(m) if n.endswith('lora_B'))
    with torch.no_grad():
        for n,p in lora_named_parameters(m):
            if n.endswith('lora_B'):p.add_(.01*p.grad)
    assert not torch.equal(m(x),before)
