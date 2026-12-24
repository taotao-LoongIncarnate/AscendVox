"""One owner holding the E175-B attention context. Do not enter concurrently with a request."""
from contextlib import contextmanager

@contextmanager
def replay_encoder(enc,graph):
    from transformers.modeling_outputs import BaseModelOutput
    if graph.enc is not enc or 'forward' in vars(enc) or not graph.ready:
        raise ValueError('wrong encoder graph or existing override')
    def forward(input_features,*,return_dict=True):
        if return_dict is not True:raise ValueError('full-window return contract only')
        return BaseModelOutput(last_hidden_state=graph(input_features))
    enc.forward=forward
    try:yield
    finally:
        if enc.forward is not forward:raise RuntimeError('changed encoder during replay')
        del enc.forward
