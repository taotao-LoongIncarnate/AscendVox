class Enc:
    def __new__(cls,owner,graph_type):
        return owner.factory211.build(graph_type,owner._engine.enc)
