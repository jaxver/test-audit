// Auto-injected by test-audit M4.3 schemata emitter. Removed on FileRestoreGuard drop.
#pragma warning disable
#nullable disable
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;

public static class __TaSchemata
{
    public static int ActiveMutantId = ParseInitialMutantId();
    private static readonly object Gate = new object();
    private static MemoryMappedFile _mmf;
    private static MemoryMappedViewAccessor _view;
    private static readonly HashSet<int> MemHits = new HashSet<int>();
    public static int ProdFramesHit;
    public static int AssertionsExecuted;
    public static readonly int MaxSlots = 4096;

    private static int ParseInitialMutantId()
    {
        var raw = Environment.GetEnvironmentVariable("TA_MUTANT_ID");
        return int.TryParse(raw, out var v) ? v : 0;
    }

    private static void EnsureMapped()
    {
        if (_view != null) return;
        var path = Environment.GetEnvironmentVariable("TA_HIT_FILE");
        if (string.IsNullOrEmpty(path)) return;
        try
        {
            var fs = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.ReadWrite);
            if (fs.Length < MaxSlots) fs.SetLength(MaxSlots);
            _mmf = MemoryMappedFile.CreateFromFile(fs, null, MaxSlots, MemoryMappedFileAccess.ReadWrite, HandleInheritability.None, false);
            _view = _mmf.CreateViewAccessor(0, MaxSlots, MemoryMappedFileAccess.ReadWrite);
        }
        catch { _view = null; }
    }

    public static bool Reach(int siteId)
    {
        ProdFramesHit++;
        if (ActiveMutantId == 0) RecordHit(siteId);
        return ActiveMutantId == siteId;
    }

    public static void Mark(int siteId)
    {
        if (ActiveMutantId == 0) RecordHit(siteId);
    }

    private static void RecordHit(int siteId)
    {
        if (siteId <= 0 || siteId >= MaxSlots) return;
        lock (Gate)
        {
            MemHits.Add(siteId);
            try { EnsureMapped(); _view?.Write(siteId, (byte)1); } catch { }
        }
    }

    public static void BeginJob(int mutantId)
    {
        ActiveMutantId = mutantId;
        lock (Gate)
        {
            ProdFramesHit = 0;
            AssertionsExecuted = 0;
            MemHits.Clear();
            try
            {
                EnsureMapped();
                if (_view != null) for (int i = 0; i < MaxSlots; i++) _view.Write(i, (byte)0);
            }
            catch { }
        }
    }

    public static int[] SnapshotHits()
    {
        var ids = new SortedSet<int>();
        lock (Gate)
        {
            foreach (var h in MemHits) ids.Add(h);
            try
            {
                EnsureMapped();
                if (_view != null) for (int i = 1; i < MaxSlots; i++) if (_view.ReadByte(i) != 0) ids.Add(i);
            }
            catch { }
        }
        return new List<int>(ids).ToArray();
    }

    public static void RecordProdHit() { ProdFramesHit++; }
    public static void RecordAssertHit() { AssertionsExecuted++; }
}
