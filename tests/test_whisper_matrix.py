"""No-network regression of pinned header and compatibility evidence boundaries."""
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    STAGE=Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path[:0]=[str(STAGE/"app"),str(ROOT/"tools"),str(ROOT/"tests")]
import av_paths
import prepare_whisper_headers as headers
import whisper_matrix as matrix
from models.whisper import ct2,registry,sources
from models.whisper.shape import Shape


REPO="openai/whisper-tiny"


def pin(raw,*,file="model.safetensors",full_bytes=1000):
    return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),revision="a"*40,file=file,
                full_bytes=full_bytes)


class Response(io.BytesIO):
    def __init__(self,data=b"data",status=206,**headers):
        super().__init__(data)
        self.status=status
        self.headers={"Content-Range":"bytes 0-3/1000","Content-Length":"4",**headers}
        self.requested=[]

    def read(self,n=-1):
        self.requested.append(n)
        return super().read(n)

    def geturl(self):
        return "https://huggingface.co/path"


class Headers(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ,{},clear=True))

    def test_pins_are_bound_to_entire_lock(self):
        plans=headers.plans()
        self.assertEqual(plans.keys(),sources.catalog()[0].keys())
        self.assertEqual(sum(p["bytes"] for k,p in plans.items() if k!=sources.NAIJAVOX),1221194)
        self.assertEqual(plans[sources.NAIJAVOX]["bytes"],149856)
        self.assertEqual(sum(p["file"]=="model.bin" for p in plans.values()),17)
        raw=headers.PINS.read_bytes()
        path=self.root/"pins.json"
        with patch.object(headers,"PINS",path):
            for case in ("missing","digest","size","lock"):
                doc=json.loads(raw)
                if case=="missing": del doc["headers"][REPO]
                if case=="digest": doc["headers"][REPO]["sha256"]="z"*64
                if case=="size": doc["headers"][REPO]["bytes"]=512*1024+1
                if case=="lock": doc["lock_sha256"]="a"*64
                path.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    headers.plans()

    def test_no_full_response_or_unbounded_read(self):
        opener=Mock()
        response=opener.open.return_value=Response()
        self.assertEqual(headers.fetch(opener,REPO,pin(b"data")),b"data")
        self.assertEqual(response.requested,[4])
        req=opener.open.call_args.args[0]
        self.assertEqual(req.get_header("Range"),"bytes=0-3")
        self.assertEqual(req.full_url,"https://huggingface.co/"+REPO+"/resolve/"+"a"*40+"/model.safetensors")
        for wrong in (Response(status=200),Response(**{"Content-Range":"bytes 0-3/999"}),
                      Response(**{"Content-Length":"5"}),Response(**{"Content-Encoding":"gzip"})):
            opener.open.return_value=wrong
            with self.assertRaisesRegex(ValueError,"byte range"):
                headers.fetch(opener,REPO,pin(b"data"))
            self.assertEqual(wrong.requested,[])
        for bad in (b"d",b"DATA"):
            opener.open.return_value=Response(bad)
            with self.assertRaisesRegex(ValueError,"differ"):
                headers.fetch(opener,REPO,pin(b"data"))
        opener.open.side_effect=urllib.error.HTTPError("https://example.org/?private=oops",401,"private",{},None)
        with self.assertRaisesRegex(ValueError,"HTTP 401") as error:
            headers.fetch(opener,REPO,pin(b"data"))
        self.assertNotIn("private",str(error.exception))

    def test_publication_offline_existing_and_tamper(self):
        target=self.root/"headers"
        table={REPO:pin(b"data"),"openai/whisper-base":pin(b"data")}
        opener=Mock()
        with patch.object(headers,"plans",return_value=table),patch.object(
                headers.urllib.request,"build_opener",return_value=opener) as network:
            self.assertFalse(headers.collect(None,False)["headers_verified"])
            with self.assertRaises(ValueError):
                headers.collect(target,False)
            with patch.dict(os.environ,{"HF_HUB_OFFLINE":"1"}),self.assertRaisesRegex(ValueError,"offline"):
                headers.collect(target,True)
            with self.assertRaisesRegex(ValueError,"outside"):
                headers.collect(av_paths.APP/"forbidden",True)
            network.assert_not_called()
            opener.open.side_effect=[Response(),Response(b"DATA")]
            with self.assertRaisesRegex(ValueError,"differ"):
                headers.collect(target,True)
            self.assertFalse(list(self.root.iterdir()))
            opener.open.side_effect=[Response(),Response()]
            result=headers.collect(target,True)
            self.assertTrue(result["headers_verified"])
            self.assertFalse(result["weights_verified"] or result["device_verified"])
            network.reset_mock()
            self.assertEqual(headers.collect(target,False),result)
            path=target/REPO/"model.safetensors.header"
            path.write_bytes(b"DATA")
            with self.assertRaisesRegex(ValueError,"wrong header digest"):
                headers.collect(target,True)
            self.assertEqual(path.read_bytes(),b"DATA")
            path.unlink()
            path.symlink_to(target/"openai/whisper-base/model.safetensors.header")
            with self.assertRaisesRegex(ValueError,"linked"):
                headers.collect(target,False)
            network.assert_not_called()

    def test_tensor_directory_without_payload(self):
        geom=Shape(4,1,1,1,1,16,16,80)
        meta=dict(shape=asdict(geom),vocab=51864,projection_tied=True)
        table={}
        offset=0
        for k,shape in geom.tensors(meta["vocab"]).items():
            end=offset+2*math.prod(shape)
            table[k]=dict(dtype="F16",shape=list(shape),data_offsets=[offset,end])
            offset=end
        def header():
            data=json.dumps(table).encode()
            data+=b" "*(-len(data)%8)
            return len(data).to_bytes(8,"little")+data
        data=header()
        entry=pin(data,full_bytes=len(data)+offset)
        result=matrix.inspect_header(data,entry,meta)
        self.assertEqual(result["stored_dtypes"],{"F16":len(table)})
        with self.assertRaisesRegex(ValueError,"trailing data"):
            matrix.inspect_header(data,dict(entry,full_bytes=entry["full_bytes"]+2),meta)
        with self.assertRaisesRegex(ValueError,"before the tensor payload"):
            matrix.inspect_header(data+b"xx",pin(data+b"xx",full_bytes=entry["full_bytes"]),meta)
        with self.assertRaisesRegex(ValueError,"truncated"):
            matrix.inspect_header(data[:-1],pin(data[:-1],full_bytes=entry["full_bytes"]),meta)
        table["model.encoder.conv1.weight"]["shape"].reverse()
        with self.assertRaisesRegex(ValueError,"wrong shape"):
            matrix.inspect_header(header(),pin(header(),full_bytes=len(header())+offset),meta)

    def test_ct2_preamble_is_not_a_tensor_directory(self):
        raw=ct2.PREAMBLE.pack(6,12,b"WhisperSpec\0",3,148)
        report=matrix.inspect_header(raw,pin(raw,file="model.bin"),{})
        self.assertEqual(report,dict(kind="ct2_preamble",version=6,specification="WhisperSpec",
                                     revision=3,variables=148))
        for damaged in (raw[:-1],b"x"+raw[1:],raw[:4]+b"x"+raw[5:],raw[:6]+b"x"+raw[7:],
                        raw[:18]+b"x"+raw[19:],raw[:-4]+bytes(4)):
            with self.assertRaises(ValueError):
                matrix.inspect_header(damaged,pin(damaged,file="model.bin"),{})

    def test_upstream_reference_checks_meta_device_projection_shapes_and_extents(self):
        cfg=self.root/"config.json"
        cfg.write_bytes(b'{"vocab_size":2,"eos_token_id":1,"d_model":3}')
        sha=hashlib.sha256(cfg.read_bytes()).hexdigest()
        meta=dict(shape=dict(d_model=3),vocab=2,eos=1,projection_tied=True)
        weight=SimpleNamespace(shape=(2,3),device=SimpleNamespace(type="meta"),numel=lambda:6)
        name="model.decoder.embed_tokens.weight"
        decoder=SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight))
        model=SimpleNamespace(model=SimpleNamespace(decoder=decoder),proj_out=SimpleNamespace(weight=weight),
                              state_dict=lambda:{name:weight,"proj_out.weight":weight})
        upstream=SimpleNamespace(__version__="test",WhisperForConditionalGeneration=Mock(return_value=model),
                                 WhisperConfig=SimpleNamespace(from_dict=lambda obj:SimpleNamespace(**obj)))
        torch=SimpleNamespace(__version__="test",device=Mock(side_effect=lambda name:nullcontext()))
        def read():
            table={name:dict(dtype="F16",shape=[2,3],data_offsets=[0,12])}
            raw=json.dumps(table).encode()
            data=len(raw).to_bytes(8,"little")+raw
            return matrix.reference(cfg,sha,data,pin(data,full_bytes=len(data)+12),meta)
        with patch.dict(sys.modules,{"torch":torch,"transformers":upstream}):
            self.assertEqual(read()["tensors"],1)
            torch.device.assert_called_once_with("meta")
            for field,value,hint in (("device",SimpleNamespace(type="cpu"),"meta tensors"),
                                     ("shape",(3,2),"shape"),("numel",lambda:4,"byte span")):
                with patch.object(weight,field,value),self.assertRaisesRegex(ValueError,hint):
                    read()
            with patch.object(model.proj_out,"weight",object()),self.assertRaisesRegex(ValueError,"sharing"):
                read()
            cfg.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"configuration changed"):
                read()

    def test_full_replay_requires_the_exact_export_registration_and_identity(self):
        repo="Systran/faster-whisper-tiny"
        raw=ct2.PREAMBLE.pack(6,12,b"WhisperSpec\0",3,148)
        folder=self.root/"source"
        folder.mkdir()
        data={"model.bin":raw+b"sample","tokenizer.json":b"{}"}
        for name,content in data.items():
            (folder/name).write_bytes(content)
        pins={k:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in data.items()}
        entry=pin(raw,file="model.bin",full_bytes=len(data["model.bin"]))
        target=self.root/"registry"/("wsp-"+"f"*64)
        settings=dict(bpe_merges_sha256="b"*64,alignment_policy="normalized_table",alignment_head_count=8)
        meta=dict(**settings,vocab=51865,shape={"width":384},projection_tied=True,languages=2)
        profile=dict(files=1,geometry=meta["shape"],vocab_size=51865,projection_tied=True,languages=["en","yo"])
        card=dict(model_id=target.name,spec=dict(prompts={"en":[1]}))
        receipt=dict(**settings,source_format="ctranslate2-v6",source_dtypes={"F16":167},tensors=167,
                     weights_sha256="c"*64,weight_transform="fixture",languages=["en"],model_id=target.name,
                     verified_source_sha256=pins["model.bin"]["sha256"],registration_verified=True,
                     published=False,weights_verified=True)
        def replay():
            return matrix.replay(repo,(folder,target),meta,entry)
        with patch.object(matrix,"load",return_value=card),patch.object(
                sources,"plan",return_value=dict(files=pins)),patch.object(
                registry,"probe",return_value=profile) as probe,patch.object(
                registry,"verify_import",return_value=receipt) as verify:
            proof=replay()[1]
            self.assertEqual(proof["model_id"],target.name)
            self.assertEqual(proof["languages"],["en"])
            self.assertIn("（en）",matrix._evidence(dict(registration=proof,metadata=meta,header=None)))
            verify.assert_called_once_with(folder,target.parent,languages=["en"],expected_id=target.name,
                                           expected=pins["model.bin"]["sha256"])
            with patch.dict(card["spec"],prompts={"fr":[1]}),self.assertRaisesRegex(ValueError,"languages"):
                replay()
            with patch.dict(card,model_id="wsp-"+"a"*64),self.assertRaisesRegex(ValueError,"selection"):
                replay()
            for field,val in (("published",True),("registration_verified",False),("weights_verified",False),
                              ("verified_source_sha256",None),("model_id","wsp-"+"b"*64),
                              ("bpe_merges_sha256","c"*64),("languages",["yo"]),("alignment_head_count",7)):
                verify.return_value={**receipt,field:val}
                with self.subTest(field=field),self.assertRaises(ValueError):
                    replay()
            probe.return_value={**profile,"vocab_size":51866}
            with self.assertRaisesRegex(ValueError,"geometry"):
                replay()
            probe.return_value=profile
            verify.side_effect=ValueError("registration is missing")
            with self.assertRaisesRegex(ValueError,"missing"):
                replay()
            def change(*args,**kwargs):
                (folder/"tokenizer.json").write_bytes(b"[]")
                return receipt
            verify.side_effect=change
            with self.assertRaisesRegex(ValueError,"changed"):
                replay()
            verify.reset_mock()
            with self.assertRaisesRegex(ValueError,"mismatch"):
                replay()
            verify.assert_not_called()
            self.assertFalse(target.parent.exists())

    def test_catalog_never_claims_model_checks(self):
        args=SimpleNamespace(root=None,full=None,headers=None,transformers=False)
        report=matrix.matrix(args,Mock(side_effect=AssertionError("unexpected metadata access")))
        self.assertEqual(report["counts"],{"catalog_only":35})
        self.assertTrue(all(not any(row[k] for k in ("metadata_verified","weights_verified",
            "registration_verified","inference_verified","device_verified")) for row in report["rows"]))
        self.assertEqual(matrix.render(report).count("| 仅清单 |"),35)
        self.assertIn("原有 34 个固定版本，仅清单 34 份。另列第 35 项 Axiveri/NaijaVox-2.0，仅清单",matrix.render(report))
        args.full=[("tiny","a","wsp-"+"a"*64),("Systran/faster-whisper-tiny","b","wsp-"+"b"*64)]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            matrix.matrix(args,None)
        args.root=self.root
        args.full=[("tiny",self.root,self.root/("wsp-"+"f"*64))]
        with self.assertRaisesRegex(ValueError,"missing or linked registration"):
            matrix.matrix(args,None)
        self.assertFalse(list(self.root.iterdir()))


if __name__=="__main__":
    unittest.main()
