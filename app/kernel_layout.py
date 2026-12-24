"""Geometry to dav-2201 tile lowering, shared by the builder, host launch and capture."""
from dataclasses import dataclass,asdict
from model_shape import ABI,Shape,require,identity,digest
from pathlib import Path

@dataclass(frozen=True)
class Tiling:
    rows:int
    hidden:int
    ff:int
    heads:int
    dec_heads:int
    enc_depth:int
    dec_depth:int
    cache_length:int
    head_size:int
    tile:int
    pages:int
    planes:int
    workgroups:int
    @property
    def padded(self): return ((self.rows+self.tile-1)//self.tile)*self.tile
    @property
    def mt(self): return self.padded//self.tile
    @property
    def kt(self): return self.hidden//self.tile
    @property
    def nt(self): return self.ff//(self.workgroups*self.tile)
    @property
    def tail(self): return self.rows-self.tile*(self.mt-1)
    @property
    def fc1_elements(self): return self.workgroups*self.pages*self.tile**2
    @property
    def attention_shape(self): return self.heads,self.planes,self.tile,self.padded
    @property
    def attention_elements(self): return self.heads*self.planes*self.tile*self.padded
    @property
    def packed_bytes(self): return 2*self.dec_depth*3*self.hidden*(self.hidden+1)
    def proof(self):
        return dict(family="dav-2201",dtype="FP16",shape=asdict(self),mt=self.mt,nt=self.nt,kt=self.kt,
                    tail=self.tail,padded=self.padded,fc1_bytes=2*self.fc1_elements,
                    lane_scratch_bytes=4*self.attention_elements,packed_qkv_bytes=self.packed_bytes)
    def header(self):
        fields=dict(HIDDEN=self.hidden,FF=self.ff,ROWS=self.rows,PADDED=self.padded,HEADS=self.heads,
                    TILE=self.tile,GROUPS=self.workgroups,MT=self.mt,KT=self.kt,NT=self.nt,
                    TAIL=self.tail,PAGES=self.pages,FC1_RING_BYTES=2*self.fc1_elements)
        return ("// Generated from the verified native model contract. Do not edit.\n#pragma once\n"+
                "".join(f"#define LV3_{k} {v}\n" for k,v in fields.items())).encode('ascii')

def lower(g):
    # An incompatible geometry must never call a previously built kernel.
    require(g==ABI and g.head==g.enc_head,"unsupported native operator family")
    r=Tiling(g.max_source_positions,g.d_model,g.encoder_ffn_dim,g.encoder_attention_heads,
             g.decoder_attention_heads,g.encoder_layers,g.decoder_layers,g.cache_len,g.enc_head,128,4,2,20)
    require(r.hidden==r.tile*r.kt and r.ff==r.workgroups*r.tile*r.nt and r.tile%r.head_size==0 and
            r.rows*r.ff<=r.attention_elements and
            r.rows*r.hidden+r.padded*r.hidden+r.fc1_elements<=r.attention_elements,"tile or scratch overflow")
    return r

NATIVE=lower(ABI)

def installed(path):
    d=Path(path)
    require((d/'encoder_layout.h').read_bytes()==NATIVE.header(),'compiled layout source mismatch')
    return dict(layout=NATIVE.proof(),template_sha256=digest(d/'ff692.asc'),header_sha256=digest(d/'encoder_layout.h'))
