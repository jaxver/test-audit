// Auto-injected by test-audit M4.3 warm-worker host. Removed on FileRestoreGuard drop.
#pragma warning disable
#nullable disable
using System;
using System.Reflection;
using System.Text;
using System.Text.Json;

public static class TaWarmHost
{
    [System.Runtime.CompilerServices.ModuleInitializer]
    internal static void __TaBoot()
    {
        if (Environment.GetEnvironmentVariable("TA_WARM_WORKER") == "1")
        {
            Environment.Exit(RunInteractive(typeof(TaWarmHost).Assembly));
        }
    }

    public static int RunInteractive(Assembly assembly)
    {
        var oneShot = Environment.GetEnvironmentVariable("TA_STANDBY_PIPE") == "1";
        Console.WriteLine("{\"ready\":true}");
        Console.Out.Flush();
        string line;
        while ((line = Console.ReadLine()) != null)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string methodId;
            int mutantId;
            try
            {
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                if (root.TryGetProperty("cmd", out var cmd) && cmd.GetString() == "exit") break;
                methodId = root.GetProperty("test_method").GetString() ?? "";
                mutantId = root.TryGetProperty("mutant_id", out var mid) ? mid.GetInt32() : 0;
            }
            catch (Exception ex)
            {
                Console.WriteLine(ErrorJson("HostProtocolException", ex.Message));
                Console.Out.Flush();
                continue;
            }

            __TaSchemata.BeginJob(mutantId);
            bool ok = true;
            string exType = null, exMsg = null;
            try { Invoke(assembly, methodId); }
            catch (TargetInvocationException tie) { ok = false; Capture(tie.InnerException ?? tie, out exType, out exMsg); }
            catch (Exception ex) { ok = false; Capture(ex, out exType, out exMsg); }

            var hits = __TaSchemata.SnapshotHits();
            var sb = new StringBuilder();
            sb.Append("{\"ok\":").Append(ok ? "true" : "false");
            sb.Append(",\"exception_type\":").Append(exType == null ? "null" : JsonSerializer.Serialize(exType));
            sb.Append(",\"exception_message\":").Append(exMsg == null ? "null" : JsonSerializer.Serialize(exMsg));
            sb.Append(",\"prod_frames_hit\":").Append(__TaSchemata.ProdFramesHit);
            sb.Append(",\"assertions_executed\":").Append(__TaSchemata.AssertionsExecuted);
            sb.Append(",\"reached_site_ids\":[").Append(string.Join(",", hits)).Append("]}");
            Console.WriteLine(sb.ToString());
            Console.Out.Flush();
            if (oneShot) break;
        }
        return 0;
    }

    private static string ErrorJson(string type, string message)
    {
        return "{\"ok\":false,\"exception_type\":" + JsonSerializer.Serialize(type)
            + ",\"exception_message\":" + JsonSerializer.Serialize(message)
            + ",\"prod_frames_hit\":0,\"assertions_executed\":0,\"reached_site_ids\":[]}";
    }

    private static void Capture(Exception ex, out string type, out string msg)
    {
        type = ex.GetType().FullName;
        msg = ex.Message;
    }

    private static void Invoke(Assembly assembly, string methodId)
    {
        var lastDot = methodId.LastIndexOf('.');
        var typeName = lastDot > 0 ? methodId.Substring(0, lastDot) : methodId;
        var methodName = lastDot > 0 ? methodId.Substring(lastDot + 1) : "Run";
        var type = assembly.GetType(typeName) ?? FindTypeBySuffix(assembly, typeName);
        if (type == null) throw new MissingMethodException("type not found: " + typeName);
        var mi = type.GetMethod(methodName, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance);
        if (mi == null) throw new MissingMethodException("method not found: " + methodId);
        object target = mi.IsStatic ? null : Activator.CreateInstance(type);
        var result = mi.Invoke(target, Array.Empty<object>());
        if (result is System.Threading.Tasks.Task task) task.GetAwaiter().GetResult();
    }

    private static Type FindTypeBySuffix(Assembly asm, string suffix)
    {
        foreach (var t in asm.GetTypes())
        {
            if (t.FullName == suffix || t.Name == suffix) return t;
        }
        return null;
    }
}
