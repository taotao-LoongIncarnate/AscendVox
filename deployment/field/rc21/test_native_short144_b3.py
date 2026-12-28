"""Offline field checks. Optionally pass --app PATH for each installed source app to test assembly."""
import argparse
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import native_short144_b3 as tool

APPS = []
PIPE = "pipe20-vec40"
CUBE = "cube20-vec40"
WIDE = "pipe20-vec40-wide16"


class Recipes(unittest.TestCase):
    def test_two_distinct_builds(self):
        old,new=tool.RC21,tool.BUILTIN_PIPE
        for a,b in ((old,new),(new,old)):
            self.assertIs(tool.identify(a.app,a.validation,a.direct),a)
            with self.assertRaisesRegex(tool.Invalid,"wrong_direct_release"):
                tool.identify(a.app,b.validation,a.direct)
            with self.assertRaisesRegex(tool.Invalid,"wrong_direct_release"):
                tool.identify(a.app,a.validation,b.direct)
        with self.assertRaisesRegex(tool.Invalid,"variant_unavailable_for_build"):
            tool.recipe(new,CUBE)
        self.assertEqual(tool.recipe(new,PIPE)["app"],new.app)
        self.assertFalse(tool.recipe(new,PIPE)["edits"])
        for variant in (PIPE,WIDE):
            a,b=(tool.recipe(build,variant) for build in (old,new))
            self.assertEqual(a["sources"],b["sources"])
            self.assertNotEqual(a["app"],b["app"])
        self.assertNotEqual(tool.recipe(new,WIDE)["sources"],new.sources)

    def test_wide_replays(self):
        # Synthetic counters. All eight widths must have capture slots. Some
        # widths may never have been replayed in a particular workload.
        sa=tool.SHARED["sa.asc"][1]
        libs={tool.V+"libcube19.so":"cube",tool.V+"sa.so":"att"}
        wide=dict(vector_blocks=40,widths=list(range(9,17)),sa_asc_sha256=sa,
                  captures=[0]*9+[1,7,1,5,1,1,1,1],replays=[0]*9+[3]+[0]*7)
        q=dict(mode="all",layers=list(range(1,32)),widths=list(range(1,17)),
               qkv_stripes=[20,192],replays=[0,6]+[0]*7,
               hashes={"libcube19.so":"cube","qbank21.py":tool.SHARED["qbank21.py"][1]})
        cube=dict(mask=7,matrices=192,library="cube",ff20_binding="fit",q21_binding="fit",
                  ff20=dict(variant="both",layer_indices=list(range(32)),fc1_stripes=[20,256],
                            hashes={"libcube19.so":"cube"}),
                  pipe20=dict(l0a_k=1280,weight_depth=4,bypass_weight_l2=True,
                              targets=["out_f19","up_q19_b3","qkv_q19_b3"]),
                  q21=q,wide22=wide)
        report=dict(cube19=cube,ascend_c={"sa.asc":sa,"sa.so":"att"},card="910B3",
                    route812=tool.ROUTE,exact8=dict(decoder_graphs=109),parity_count=8,warm_count=16,
                    registration=dict(calibration_key="fit"),stats=dict(batches=2),over18=dict(poll19=11))

        def verify(variant=WIDE):
            return tool.verify_kernel(report,variant,dict(outputs=libs))

        self.assertEqual(verify(),(6,3))
        with self.assertRaisesRegex(tool.Invalid,"wrong_kernel_geometry"):
            verify(PIPE)
        wide["replays"][9]-=1
        with self.assertRaisesRegex(tool.Invalid,"uncovered_incremental_steps"):
            verify()
        wide["replays"][9]+=1
        wide["captures"][13]=0
        with self.assertRaisesRegex(tool.Invalid,"wrong_kernel_geometry"):
            verify()

    def test_private_assembly(self):
        if not APPS:
            self.skipTest("pass --app PATH to check original release inventories")
        for origin in APPS:
            src=origin.resolve(strict=True)
            base=tool.BUILTIN_PIPE if tool.sha(src/"SHA256SUMS")==tool.BUILTIN_PIPE.app else tool.RC21
            initial=tool.read(src/"live812/settings812.json")
            counts={CUBE:9,PIPE:10,WIDE:11} if base==tool.RC21 else {PIPE:0,WIDE:4}
            for variant,count in counts.items():
                with self.subTest(build=base.name,variant=variant),tempfile.TemporaryDirectory() as tmp:
                    app=Path(tmp).resolve()/"copy"
                    tool.stage_app(src,app,base)
                    before=tool.sha(src/"SHA256SUMS")
                    report=tool.configure_variant(app,variant,base)
                    self.assertEqual(len(report["files"]),count)
                    self.assertEqual(report["base_app_sha256"],before)
                    self.assertEqual(report["app_sha256"],tool.sha(app/"SHA256SUMS"))
                    expected=initial.copy()
                    if variant==WIDE:
                        expected.update(Q21_WIDTHS="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16",
                                        WIDE22="9,10,11,12,13,14,15,16")
                    self.assertEqual(tool.read(app/"live812/settings812.json"),expected)
                    self.assertFalse((src/"SHA256SUMS").samefile(app/"SHA256SUMS"))
            tool.verify_copy(src,base.app,base.sources)


if __name__=="__main__":
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument("--app",action="append",default=[],type=Path)
    APPS=options.parse_args().app
    unittest.main(argv=sys.argv[:1])
