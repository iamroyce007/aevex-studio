"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

interface Event { ts: string; action: string; resource_type: string; resource_id: string; actor_id: string | null; details: Record<string, unknown> }

export default function AuditTab({ cid }: { cid: string }) {
  const q = useQuery({ queryKey: ["audit", cid], queryFn: () => api<Event[]>(`/characters/${cid}/audit`) });
  return (
    <div className="rounded border border-line bg-panel overflow-hidden">
      <table className="w-full text-xs">
        <thead className="text-mute text-left"><tr><th className="p-2">When</th><th>Action</th><th>Resource</th><th>Details</th></tr></thead>
        <tbody>
          {q.data?.map((e, i) => (
            <tr key={i} className="border-t border-line align-top">
              <td className="p-2 whitespace-nowrap text-mute">{new Date(e.ts).toLocaleString()}</td>
              <td className="pr-2">{e.action}</td>
              <td className="pr-2 text-mute">{e.resource_type}</td>
              <td className="pr-2 font-mono text-[10px] text-mute break-all">{JSON.stringify(e.details).slice(0, 220)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {q.isError && <div className="p-3 text-xs text-bad">{String(q.error)}</div>}
    </div>
  );
}
