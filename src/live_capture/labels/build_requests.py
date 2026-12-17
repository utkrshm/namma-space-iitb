import json
from pathlib import Path
frames=json.load(open('/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/frames.json'))['frames']
img=Path('/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/images')
PROMPT='''You are labelling one frame from a walkthrough video of an indoor building, for a navigation map.
Report ONLY these landmark types, and nothing else:
- door: a door or doorway (closed, open or glass). One box per door.
- fire extinguisher: a fire extinguisher cylinder or its wall cabinet
- fire exit: an emergency/fire exit sign, or the exit door it marks
- podium: a lectern or podium
- stage: a raised stage or platform for speakers/performers
- stairs: a staircase (one box for the whole flight)
- lift: an elevator door or lift lobby
- restroom: a toilet/washroom door or its sign
- reception: a reception or help desk
- projector screen: a projector screen or large presentation display
- fire alarm / hose reel: a fire alarm panel, call point or hose reel
- first aid: a first-aid box or sign
- room sign: a sign naming or numbering one specific room, hall, lab or office (give its text)
- floor sign: a sign stating the floor you are on (give its text)
Never report chairs, seats, benches, tables, bags, people, bins, posters, notices, windows,
lights, switches, pipes, plants or any other furniture or clutter. Only report an item that is
clearly visible; skip anything cut off or too small to recognise. Most frames contain only a few
landmarks; an empty list is fine.
For each detection give: category exactly as named above, bbox [left,top,right,bottom] in 0..1000
of this image, text (exact readable sign text, otherwise null), confidence high/medium/low.
Return one line of minified JSON only: {"detections":[{"category":"door","bbox":[0,0,100,100],"text":null,"confidence":"high"}]}.'''
retry=PROMPT+"\nRespond briefly with valid complete JSON; use null for unreadable text."
idx=list(range(0,len(frames),2))
# evenly spread sample first so the prompt can be judged early, then the rest
first=idx[::max(1,len(idx)//64)][:64]; rest=[i for i in idx if i not in set(first)]
with open('requests.jsonl','w') as f:
    for i in first+rest:
        f.write(json.dumps({"key":i,"images":[str(img/frames[i]['name'])],"prompt":PROMPT,"retry_prompt":retry})+"\n")
print(len(idx),'requests; first chunk',len(first), frames[0]['name'])
