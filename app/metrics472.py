"""Join timing histograms. Storage is fixed by the graph family, never by traffic."""
from threading import Lock
class Joins:
    __slots__ = ('_lock','_rows')
    def __init__(self):
        self._lock=Lock()
        # Old rows 0..4. Each bucket keeps a count, three sums, and three high water marks.
        self._rows=[[0]*7 for _ in range(5)]
    def append(self,event):
        _,_,start,ready,at,end,old=event
        a,b,c=ready-start,at-ready,end-at
        with self._lock:
            x=self._rows[len(old)]
            x[0]+=1
            x[1]+=a
            x[2]+=b
            x[3]+=c
            x[4]=max(x[4],a)
            x[5]=max(x[5],b)
            x[6]=max(x[6],c)
    def snapshot(self):
        with self._lock:
            values=[row.copy() for row in self._rows]
        return dict(prompts=sum(row[0] for row in values),
                    joined=sum(row[0] for row in values[1:]),
                    columns=['count','producer_ns','ready_to_owner_ns','finish_ns',
                             'max_producer_ns','max_ready_to_owner_ns','max_finish_ns'],
                    by_existing_rows=values)
