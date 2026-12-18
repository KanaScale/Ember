"""Keep greedy decisions and checkpoint transitions in lockstep across ranks."""
from types import SimpleNamespace


class DraftGroup:
    def __init__(self,group,capacity):
        self.group,self.capacity = group,capacity
        self.state = self
        self.live = {}
        self.starts = []

    @property
    def free(self):
        return self.capacity-len(self.live)

    def start(self,key,job):
        self.live[key]=job
        self.starts.append((key,job.rows[0],job.body['limit'],job.body['mtp'].eos))

    def release(self,key):
        self.group.call('drop',key)
        del self.live[key]

    def advance(self):
        # Group.call verifies that every rank committed the same tokens before
        # the coordinator publishes them. Only the new token IDs cross the pipe.
        events,done=self.group.call('advance',self.starts)
        self.starts.clear()
        for key,token in events:
            job=self.live[key]
            job.results.append(token)
            if job.body['sink'] is not None:
                job.body['sink'].put(job.results.copy())
        for key,result in done.items():
            result['token_ids']=self.live.pop(key).results
        return done


class RankDraft:
    def __init__(self,mtp):
        self.mtp=mtp
        self.events=[]

    def release(self,key):
        self.mtp.release(key)

    def advance(self,starts):
        self.events.clear()
        for key,ids,limit,eos in starts:
            sink=SimpleNamespace(put=lambda output,k=key:self.events.append((k,output[-1])))
            body=dict(limit=limit,mtp=SimpleNamespace(temp=0,eos=eos),sink=sink)
            self.mtp.start(key,SimpleNamespace(rows=[ids],body=body,
                                               future=SimpleNamespace(cancelled=lambda:False)))
        done=self.mtp.advance()
        for result in done.values():
            del result['token_ids']
        return self.events,done
