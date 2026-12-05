import sys,os,json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import ghep_model
ghep_model._clear_landmark_cache = lambda pid: None  # điểm mốc đã có sẵn trong landmarks_pixar.json
ids=sys.argv[1:]
KQ=os.path.join(HERE,"ket_qua_new")
rm=json.load(open(os.path.join(HERE,"rig_map.json")))
r=ghep_model.run_batch(ids,rm,KQ,os.path.join(KQ,"_b3_parts"),os.path.join(KQ,"_pixar"),eye_style="dataset_cut")
json.dump(r,open(os.path.join(HERE,"run_eye_result.json"),"w"),indent=1,ensure_ascii=False)
