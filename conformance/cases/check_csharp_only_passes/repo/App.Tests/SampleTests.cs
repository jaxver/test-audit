public class SampleTests
{
    private readonly Calculator _sut = new Calculator();

    [Fact]
    public void One() { Assert.Equal(2, _sut.Add(1, 1)); }

    [Theory]
    [InlineData(1)]
    public void Two(int x) => Assert.Equal(x, _sut.Add(x, 0));

    [RealBackendFact]
    public async Task Three() { await _sut.RunAsync($"{{literal {1}}}"); }

    public void NotATest() { }
}
