public class T
{
    [FactAttribute]
    public void A() { }

    [RealBackendTheory]
    public void B() { }

    [Trait("k", "v"), NUnit.Framework.TestAttribute]
    public void C() { }

    [TestFixture]
    public void D() { }
}
