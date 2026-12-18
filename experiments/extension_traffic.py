"""Paired mixed-traffic LOADs. Only prompt content and scheduling flags vary."""
from experiments.startup_fairness import write

def workloads():
    p='Repeat exactly: '+('red blue green '*10)+'red'
    q=p.replace('red','orange')
    x=('A lighthouse keeper discovers an unsigned letter tucked inside a brass compass. '
       'Continue the mystery with vivid sensory details and an unexpected clue. Use the third person throughout. The wind')
    y=('A museum guide is explaining how light changes the appearance of an oil painting. '
       'Describe the scene for a curious visitor, starting with the shadows. Include an everyday comparison. The')
    orchard='Summarize this text: '+('Apples grow on trees in the orchard. '*32)
    town=("At dawn a narrow ferry left the pier beneath the old clock tower. A passenger in a yellow coat "
          "carried a folded map and a wooden box marked with the initials of a retired surveyor. On the other "
          "bank a bicycle courier waited beside a cart stacked with empty glass bottles. From the deck you could "
          "see a row of warehouses whose brick walls bore the pale outlines of advertisements for soap and tea. "
          "A temporary bridge had been proposed there after the spring flood swept away three sections of railway track. "
          "The district council had promised to hold a public meeting before work began, but the notice board outside "
          "the library still listed only a poetry reading and a demonstration of traditional boat building. "
          "Inside the cabin an engineer studied photographs of cracks in the stone embankment while two children "
          "counted the gulls that circled above a fishing vessel. By noon the tide would uncover a strip of mud "
          "where volunteers had recently found pottery, fragments of rope and an unusually heavy iron key. "
          "The local newspaper had sent a young reporter to find out why the crossing was still running after "
          "a warning about strong currents. She had borrowed a camera from her uncle and packed a fresh notebook, "
          "a pencil and a small tin of ginger biscuits. When the ferry slowed at the bend, the reporter noticed "
          "a figure standing in a patch of reeds. A flash of silver caught her eye. For a moment she wondered if someone on shore was using a mirror to signal the captain, but the pattern was uneven and the reflection moved slowly toward the water like a leaf carried by a gentle breeze from across the river. Continue this story with specific details and a surprising discovery. "
          "She raised the camera and")
    first='The capital of France is'
    return {'repeat':[first,p,q,orchard], 'plain':[first,p,q,town],
            'skew':[first,p,y,town], 'draft':[first,x,y,orchard], 'low':[first,x,y,town]}


def additional():
    base=workloads()
    first,p,_,town=base['plain']
    a=('Far below the surface of the sea, a small research submarine approaches an unfamiliar volcanic vent. '
       'Describe the first observation from the perspective of the pilot in vivid detail. I saw')
    b=('On a rainy morning in Kyoto, a visitor walks into a workshop where paper lanterns are made by hand. '
       'Describe the materials, tools, sounds and smells. Inside,')
    seq='Continue counting: '+', '.join(str(x) for x in range(1,11))+','
    return {'narrative':[first,a,b,town], 'split':[first,p,b,town],
            'series':[first,seq,seq.replace('counting','writing'),town]}


def repeat_fraction(ids):
    triples = list(zip(ids,ids[1:],ids[2:]))
    return 1-len(set(triples))/len(triples)


def measure(engine,folder,wave):
    prompts = additional() if 'trafficmore' in folder.name else workloads()
    length=64 if 'trafficshort' in folder.name else 96
    if length==64:
        prompts={'low':prompts['low']}
    probe = 'trafficprobe' in folder.name
    if probe:
        prompts={k:prompts[k] for k in ('skew','draft','low')}
    encoded = {k:[engine.tokenizer.encode(x,add_special_tokens=True) for x in p] for k,p in prompts.items()}
    assert all(list(map(len,p))==[5,34,34,327] for p in encoded.values())
    write(folder/'traffic.json',dict(prompts=prompts,encoded=encoded))
    # The score dispatch uses this exact signature. Compare with every rank's
    # recorded replay count after shutdown, including warm-up.
    rpc = engine._rpc
    hits = 0
    def observe(op,**kw):
        nonlocal hits
        if (op=='sample_batch' and kw.get('ordinary') and kw.get('verify')
                and kw.get('verify_rows') is None and 'chunks' in kw):
            chunks=kw['chunks']
            n=sum(len(c.token_ids) for c in chunks)
            if (n,len(chunks)) in engine.config.verification_shapes:
                if probe:
                    # Existing row selection with identity indices keeps the same
                    # score order and bypasses the dedicated verification graph.
                    # Diagnostic only: has extra row indexing, not a speed baseline.
                    kw['verify_rows']=list(range(n))
                else:
                    hits+=1
        return rpc(op,**kw)
    engine._rpc=observe
    cases={}
    try:
        for key,inputs in prompts.items():
            warm=wave(inputs,128,length)
            rows=[]
            for _ in range(3):
                before=hits
                row=wave(inputs,128,length)
                row['hits']=hits-before
                rows.append(row)
            write(folder/(key+'.json'),[warm,*rows])
            repeatable=all(r['ids']==warm['ids'] for r in rows)
            cases[key]=dict(steady=192e9/sum(r['right']-r['left'] for r in rows),
                overall=12*length*1e9/sum(r['end']-r['start'] for r in rows),
                first_ms=sum(r['first'] for r in rows)/3e6,
                gap_ms=max(r['ordinary_gap'] for r in rows)/1e6,
                repeatable=repeatable,repeat_fraction=[repeat_fraction(ids) for ids in warm['ids']],
                hits=sum(r['hits'] for r in rows))
            print(key,cases[key],flush=True)
    finally:
        del engine._rpc
    write(folder/'service.json',dict(verified=all(c['repeatable'] for c in cases.values()),
                                      cases=cases,total_hits=hits))
